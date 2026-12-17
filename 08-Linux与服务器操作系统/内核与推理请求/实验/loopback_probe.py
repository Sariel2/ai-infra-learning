"""仅在IPv4本机回环上演示两轮非阻塞接收。只解析本程序生成的固定报文。"""
import argparse
import json
import selectors
import socket


def make_request():
    body = b'{"prompt":"' + b'x' * 1779 + b'"}'
    head = (b'POST /toy HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n'
            b'Content-Length: 1792\r\nX-Fill: ')
    head += b'a' * (256 - len(head) - 4) + b'\r\n\r\n'
    if (len(head), len(body)) != (256, 1792):
        raise ValueError('核对教学样本长度')
    return head + body


def drain(selector, conn, data, target, size):
    calls = 0
    while True:
        if not selector.select(timeout=3):
            raise TimeoutError('未等到可读事件')
        while True:
            try:
                block = conn.recv(size)
            except BlockingIOError:
                if len(data) >= target:
                    return calls
                break
            if not block:
                raise EOFError('发送端提前结束')
            calls += 1
            data.extend(block)


def probe(size=4096):
    if not 1 <= size <= 65536:
        raise ValueError('每次读取上限应在1到65536字节间')
    request = make_request()
    data, rows = bytearray(), []
    with socket.socket() as listener, socket.socket() as client, selectors.DefaultSelector() as ready:
        listener.settimeout(3)
        listener.bind(('127.0.0.1', 0))
        listener.listen(1)
        client.settimeout(3)
        client.connect(listener.getsockname())
        server, _ = listener.accept()
        with server:
            server.setblocking(False)
            ready.register(server, selectors.EVENT_READ)
            # 发送下一段之前，必须确认前一段已被接收方读完。
            for end in (1200, 2048):
                client.sendall(request[len(data):end])
                calls = drain(ready, server, data, end, size)
                head, sep, body = bytes(data).partition(b'\r\n\r\n')
                if not sep or len(data) != end:
                    raise ValueError('样本边界不匹配')
                length = int(head.split(b'Content-Length: ')[1].split(b'\r\n')[0])
                rows.append((len(data), len(body), length - len(body), calls))
            if len(body) != length or json.loads(body)['prompt'] != 'x' * 1779:
                raise ValueError('正文不完整')
            ready.unregister(server)
            server.settimeout(3)
            # 仅演示回包，模拟一个已结束的短流，不执行模型推理。
            stream = b'data: ok\n\ndata: [DONE]\n\n'
            header = (b'HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n'
                      b'Content-Length: %d\r\nConnection: close\r\n\r\n' % len(stream))
            server.sendall(header + stream)
            server.shutdown(socket.SHUT_WR)
            reply = bytearray()
            while True:
                part = client.recv(1024)
                if not part:
                    break
                reply.extend(part)
            if reply != header + stream:
                raise ValueError('响应不匹配')
        return type(ready).__name__, rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--read-size', type=int, default=4096)
    kind, results = probe(parser.parse_args().read_size)
    print(kind, '累计字节 正文字节 还缺字节 成功读取次数')
    for i, row in enumerate(results, 1):
        print('第%d轮' % i, *row)
    print('客户端已校验首段和结束标记')
