import requests, re
r = requests.get('http://localhost:20241/metrics', timeout=5)
urls = re.findall(r'https://[a-zA-Z0-9-]+\.trycloudflare\.com', r.text)
if urls:
    print('Found tunnel URL(s):')
    for u in set(urls):
        print('  ' + u)
else:
    print('No tunnel URL found in metrics')
    urls = re.findall(r'https?://[^\s<>"\\{\}\|^`]+', r.text)
    for u in set(urls):
        if 'trycloudflare' in u or 'cloudflare' in u:
            print('  Found: ' + u)