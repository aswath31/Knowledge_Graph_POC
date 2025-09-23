import requests

API_KEY = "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"
url = "https://integrate.api.nvidia.com/v2/llms"

headers = {
    "Authorization": f"Bearer {API_KEY}"
}

try:
    resp = requests.get(url, headers=headers, timeout=10)
    if resp.status_code == 200:
        print("✅ API key is valid!")
        print("Available models:", resp.json())
    elif resp.status_code == 401:
        print("❌ API key is invalid or expired!")
    else:
        print(f"⚠️ Unexpected status code: {resp.status_code}", resp.text)
except Exception as e:
    print(f"Error connecting to NVIDIA NIM API: {e}")
