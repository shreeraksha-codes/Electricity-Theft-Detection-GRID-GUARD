import importlib.util
mods=['tensorflow','keras','torch']
for m in mods:
    print(m, bool(importlib.util.find_spec(m)))
