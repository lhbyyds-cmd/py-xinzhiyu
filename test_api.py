import urllib.request
import json

data = json.dumps({
    "question": "计算机学院有哪些课程",
    "session_id": "test1"
}).encode("utf-8")

req = urllib.request.Request(
    "http://127.0.0.1:5000/api/chat",
    data=data,
    headers={"Content-Type": "application/json"}
)

try:
    resp = urllib.request.urlopen(req, timeout=90)
    result = json.loads(resp.read().decode())
    print("Status: OK")
    print("Answer:", result.get("answer", "")[:100])
    print("Intent:", result.get("intent"))
    print("Confidence:", result.get("confidence"))
except Exception as e:
    print(f"Error: {e}")
