# ════════════════════════════════════════════════════════════════
#  FINAL PIPELINE - Step 2: Transformer Autoencoder
# ════════════════════════════════════════════════════════════════

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=512):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe  = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() *
                        -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1)])


class TransformerAE(nn.Module):
    def __init__(self, n_features=76, d_model=128, nhead=8,
                 num_encoder_layers=4, num_decoder_layers=4,
                 dropout=0.1):
        super().__init__()
        self.input_proj  = nn.Linear(n_features, d_model)
        self.output_proj = nn.Linear(d_model, n_features)
        self.pos_enc     = PositionalEncoding(d_model, dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=d_model*4,
            dropout=dropout, batch_first=True,
            norm_first=True)
        self.encoder = nn.TransformerEncoder(
            enc_layer, num_layers=num_encoder_layers,
            norm=nn.LayerNorm(d_model))

        self.bottleneck = nn.Sequential(
            nn.Linear(d_model, d_model//2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model//2, d_model)
        )

        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=d_model*4,
            dropout=dropout, batch_first=True,
            norm_first=True)
        self.decoder = nn.TransformerDecoder(
            dec_layer, num_layers=num_decoder_layers,
            norm=nn.LayerNorm(d_model))

    def forward(self, x):
        # x: (B, T, n_features)
        x_proj  = self.pos_enc(self.input_proj(x))
        enc_out = self.encoder(x_proj)
        bottled = self.bottleneck(enc_out)
        dec_out = self.decoder(x_proj, bottled)
        return self.output_proj(dec_out)


# ── DataLoaders ───────────────────────────────────────────────────────────────
X_tr_t = torch.tensor(X_train_normal)           # (N, 64, 76)
X_te_t = torch.tensor(X_test)
y_te_t = torch.tensor(y_test.astype(np.int64))

train_loader = DataLoader(TensorDataset(X_tr_t, X_tr_t),
                          batch_size=BATCH, shuffle=True,
                          drop_last=True, pin_memory=True)
test_loader  = DataLoader(TensorDataset(X_te_t, y_te_t),
                          batch_size=BATCH, shuffle=False,
                          pin_memory=True)


###########################
start_epoch = 0
best_loss = float('inf')

n_channels = X_train.shape[-1]
###################################

# ── Model ─────────────────────────────────────────────────────────────────────
model = TransformerAE(n_features=n_channels).to(DEVICE)
total_params = sum(p.numel() for p in model.parameters())
print(f"Transformer parameters: {total_params:,}")

optimizer = torch.optim.AdamW(model.parameters(),
                               lr=LR, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=EPOCHS, eta_min=1e-6)
criterion = nn.MSELoss()




##################################################
if os.path.exists(model_ckpt):
    print("Loading model checkpoint...")

    ckpt = torch.load(model_ckpt)

    model.load_state_dict(ckpt['model_state'])
    optimizer.load_state_dict(ckpt['optimizer_state'])

    start_epoch = ckpt['epoch'] + 1
    best_loss = ckpt['best_loss']

    print(f"Resuming from epoch {start_epoch}")
####################################################



# ── Training ──────────────────────────────────────────────────────────────────
print(f"\nTraining on {EPOCHS} epochs...")
print(f"Train batches: {len(train_loader)}")
train_losses = []
#best_loss    = float('inf')


for epoch in range(start_epoch, EPOCHS):
    model.train()
    epoch_loss = 0

    for X_b, _ in train_loader:
        X_b = X_b.to(DEVICE)
        optimizer.zero_grad()
        out  = model(X_b)
        loss = criterion(out, X_b)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        epoch_loss += loss.item()

    avg = epoch_loss / len(train_loader)
    train_losses.append(avg)
    scheduler.step()

    if (epoch+1) % 10 == 0:
        lr_now = optimizer.param_groups[0]['lr']
        print(f"  Epoch [{epoch+1:2d}/{EPOCHS}] "
              f"Loss: {avg:.6f} | LR: {lr_now:.6f}")

    # حفظ أحسن نموذج
    if avg < best_loss:
        best_loss = avg
        torch.save(model.state_dict(),
                   f'{base_path}\\transformer_best.pt')
        


####################################################
    torch.save({
    'epoch': epoch,
    'model_state': model.state_dict(),
    'optimizer_state': optimizer.state_dict(),
    'best_loss': best_loss
    }, model_ckpt)


##############################

print(f"\nBest Loss: {best_loss:.6f}")

# ── Reconstruction Errors ─────────────────────────────────────────────────────
print("\nCalculation reconstruction errors...")
model.load_state_dict(
    torch.load(f'{base_path}\\transformer_best.pt'))
model.eval()

def get_errors(X_np):
    ds  = TensorDataset(torch.tensor(X_np))
    dl  = DataLoader(ds, batch_size=BATCH,
                     shuffle=False, pin_memory=True)
    err = []
    with torch.no_grad():
        for (xb,) in dl:
            out = model(xb.to(DEVICE))
            # per-channel error ثم mean
            e = ((out - xb.to(DEVICE))**2)\
                .mean(dim=1)\
                .mean(dim=1)
            err.extend(e.cpu().numpy())
    return np.array(err)

train_errors = get_errors(X_train)
test_errors  = get_errors(X_test)

# ── Threshold Optimization ────────────────────────────────────────────────────
print("إيجاد أحسن threshold...")
prec, rec, thr = precision_recall_curve(y_test, test_errors)
f1s    = 2*prec*rec/(prec+rec+1e-9)
best_t = thr[np.argmax(f1s)]
y_pred = (test_errors >= best_t).astype(int)

f1  = f1_score(y_test, y_pred)
auc = roc_auc_score(y_test, test_errors)

# ── Results ───────────────────────────────────────────────────────────────────
print("\n" + "="*55)
print("Transformer Autoencoder — Results")
print("="*55)
print(f"F1-Score  : {f1:.4f}")
print(f"AUC-ROC   : {auc:.4f}")
print(f"Threshold : {best_t:.6f}")
print()
print(classification_report(y_test, y_pred,
                            target_names=['Normal','Anomaly']))

# ── Plots ─────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

axes[0].plot(train_losses, color='darkorange', linewidth=2)
axes[0].set_title('Training Loss — Transformer AE')
axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('MSE')
axes[0].grid(True, alpha=0.3)

axes[1].hist(test_errors[y_test==0], bins=80, alpha=0.6,
             color='steelblue', label='Normal', density=True)
axes[1].hist(test_errors[y_test==1], bins=80, alpha=0.6,
             color='red', label='Anomaly', density=True)
axes[1].axvline(best_t, color='black', linestyle='--',
                linewidth=2, label=f'Threshold={best_t:.4f}')
axes[1].set_title('Reconstruction Error Distribution')
axes[1].set_xlabel('MSE'); axes[1].legend()
axes[1].grid(True, alpha=0.3)

cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges', ax=axes[2],
            xticklabels=['Normal','Anomaly'],
            yticklabels=['Normal','Anomaly'])

axes[2].set_title(f'Transformer AE\nF1={f1:.4f} | AUC={auc:.4f}')
axes[2].set_ylabel('Actual'); axes[2].set_xlabel('Predicted')

plt.tight_layout()
plt.savefig(f'{base_path}\\transformer_final.png', dpi=150)
plt.show()


