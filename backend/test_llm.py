import os
import json
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

from app.vlm_analyzer import VLMContextAnalyzer

vlm = VLMContextAnalyzer()
claim = 'Perna Kalra co-founded Dalchini in 2017'

prompt = 'Fact-check: "' + claim + '"\n\nJSON only:\n{"verdict": "Verified|False|Misleading|Insufficient Evidence", "confidence": 0.0-1.0, "reasoning": "Brief analysis with specific facts from training knowledge."}'

llm = vlm.ensure_loaded()
if llm is None:
    raise RuntimeError("Qwen GGUF model is not configured or available")

response = llm.create_chat_completion(
    messages=[{'role': 'user', 'content': prompt}],
    temperature=0.1, max_tokens=200, response_format={'type': 'json_object'}
)
raw = response['choices'][0]['message']['content']
print('Raw response:', raw)
data = json.loads(raw)
print('Parsed:', data)