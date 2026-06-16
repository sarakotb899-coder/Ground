import json

with open('final.ipynb', encoding='utf-8') as f:
    d = json.load(f)

with open('model_def.py', 'w', encoding='utf-8') as out:
    for cell in d['cells']:
        if 'source' in cell:
            src = "".join(cell['source'])
            if 'class ' in src:
                out.write(src)
                out.write('\n\n')
