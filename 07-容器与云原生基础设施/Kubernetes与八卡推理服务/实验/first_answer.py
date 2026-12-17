"""离线拆分文本补全事件。时间为合成毫秒，不访问模型和网络。"""
import argparse
import codecs
import json

HEADERS = 12


def feed(empty=False):
    """模拟HTTP客户端去掉传输分帧后交给应用的若干片段。"""
    def event(text, reason):
        body = {'model': 'lesson', 'choices': [{'index': 0, 'text': text,
                                                 'finish_reason': reason}]}
        return ('data: ' + json.dumps(body, ensure_ascii=False)).encode('utf-8')

    line = event('好', None)
    cut = line.index('好'.encode('utf-8')) + 1
    pieces = [(18, b': ping\r\n\r\n')]
    if not empty:
        pieces += [(24, line[:cut]), (26, line[cut:]+b'\r\n'), (31, b'\r\n')]
    pieces += [(47, event('', 'stop')+b'\n\n'), (52, b'data: [DONE]\n\n')]
    return pieces


def read_events(pieces):
    """本实验只处理UTF-8、LF或CRLF、data字段和注释，非通用SSE客户端。"""
    decoder = codecs.getincrementaldecoder('utf-8')()
    partial = ''
    fields = []
    for ms, data in pieces:
        partial += decoder.decode(data)
        while '\n' in partial:
            line, partial = partial.split('\n', 1)
            if line.endswith('\r'):
                line = line[:-1]
            if not line:
                if fields:
                    yield ms, '\n'.join(fields)
                    fields.clear()
                continue
            key, _, value = line.partition(':')
            if key == 'data':
                fields.append(value[1:] if value.startswith(' ') else value)
    decoder.decode(b'', final=True)
    if partial or fields:
        raise ValueError('流结束时还有未分派的数据')


def measure(pieces):
    first = finish = done = None
    for ms, data in read_events(pieces):
        if done is not None:
            raise ValueError('完成标记后还有数据')
        if data == '[DONE]':
            done = ms
            continue
        obj = json.loads(data)
        if obj.get('model') != 'lesson' or len(obj.get('choices', [])) != 1:
            raise ValueError('超出本课的单结果样本')
        choice = obj['choices'][0]
        if first is None and choice['text'].strip():
            first = ms
        if choice.get('finish_reason') in ('stop', 'length'):
            finish = ms
    return {'headers': HEADERS, 'first': first, 'finish': finish, 'done': done,
            'passed': first is not None and finish is not None and done is not None
                      and first <= finish <= done}


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--empty', action='store_true', help='保留结束信息，去掉有效文字')
    result = measure(feed(cli.parse_args().empty))
    for field, title in [('headers','响应头'),('first','有效文字'),('finish','结束原因'),('done','结束标记')]:
        value = result[field]
        print(title, '未观察到' if value is None else f'{value}毫秒')
    print('本例生成检查', '通过' if result['passed'] else '未通过')
