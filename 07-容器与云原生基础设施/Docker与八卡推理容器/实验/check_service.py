"""默认只读合成响应。显式 --loopback 才向本机固定端口发一次短补全。"""
import argparse
from http.client import HTTPConnection
import json
import sys

from startup_trace import check_reply

LIMIT = 1024 * 1024


def fetch(method, path, payload=None):
    """每步独立连接，不使用代理、不跟随跳转、不记录响应正文。"""
    client = HTTPConnection('127.0.0.1', 18000, timeout=15)
    try:
        data = json.dumps(payload).encode('utf-8') if payload is not None else None
        headers = {'Content-Type': 'application/json'} if data else {}
        client.request(method, path, body=data, headers=headers)
        response = client.getresponse()
        if response.status != 200:
            raise ValueError('状态码不符合练习条件')
        raw = response.read(LIMIT + 1)
        if len(raw) > LIMIT:
            raise ValueError('响应超过练习上限')
        if path == '/health':
            return None
        return json.loads(raw)
    finally:
        client.close()


def example(method, path, payload=None):
    samples = {
        ('GET', '/health'): None,
        ('GET', '/v1/models'): {'data': [{'id': 'lesson'}]},
        ('POST', '/v1/completions'): {
            'model': 'lesson', 'choices': [{'text': '4', 'finish_reason': 'stop'}],
            'usage': {'completion_tokens': 1},
        },
    }
    return samples[method, path]


def probe(request):
    """按顺序短路，失败后不进入下一步。"""
    try:
        request('GET', '/health')
    except Exception:
        return 1
    try:
        models = request('GET', '/v1/models')
        items = models.get('data') if isinstance(models, dict) else None
        if not isinstance(items, list) or not any(
                isinstance(row, dict) and row.get('id') == 'lesson' for row in items):
            return 2
    except Exception:
        return 2
    try:
        body = request('POST', '/v1/completions', {
            'model': 'lesson', 'prompt': '2 + 2 =', 'max_tokens': 8,
            'temperature': 0, 'stream': False, 'n': 1,
        })
        return 0 if check_reply(body) else 3
    except Exception:
        return 3


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--loopback', action='store_true',
                        help='仅在已确认授权的本机练习服务上使用，产生一次真实推理')
    args = parser.parse_args()
    print('本机练习服务' if args.loopback else '离线合成响应')
    status = probe(fetch if args.loopback else example)
    print(('三项通过。尚未验证答案正确性和八卡分工。',
           '第1步未通过。检查连接、健康响应和超时。',
           '第2步未通过。检查模型列表和服务名。',
           '第3步未通过。检查补全响应及结束原因。')[status])
    sys.exit(status)
