import json

with open(r'C:\Users\Tran Khang\.gemini\antigravity\brain\2779d3f0-e06d-4113-98da-8599004bd31f\.system_generated\logs\transcript_full.jsonl', 'r', encoding='utf-8') as f:
    for line in f:
        data = json.loads(line)
        if data.get('source') == 'USER_EXPLICIT':
            last_user_prompt = data.get('content', '')

with open('audit_results/user_prompt_full.txt', 'w', encoding='utf-8') as f_out:
    f_out.write(last_user_prompt)

print("Saved prompt, length:", len(last_user_prompt))
