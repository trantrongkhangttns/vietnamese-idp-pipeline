import json, os, glob

for f in sorted(glob.glob("evaluation/out/*.json")):
    data = json.load(open(f, encoding='utf-8'))
    vm_count = 0
    qnh_count = 0
    total = len(data)
    samples = []
    for k, v in data.items():
        pred = v.get('pred', {})
        text_dump = " ".join(str(val) for val in pred.values())
        if "VM+" in text_dump or "vm+" in text_dump.lower():
            vm_count += 1
            samples.append((k, text_dump[:100]))
        if "QNH" in text_dump:
            qnh_count += 1
    print(f"File: {f} (total {total}) -> VM+ found: {vm_count}, QNH found: {qnh_count}")
    if samples:
        print(f"   Sample: {samples[0]}")
