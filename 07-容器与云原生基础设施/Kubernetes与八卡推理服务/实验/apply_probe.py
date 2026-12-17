"""观察真实kubectl如何提交两份教学对象。仅本机模拟端，不读取现有集群配置。"""
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from threading import Thread
from urllib.parse import parse_qs, urlsplit

LAB = Path(__file__).resolve().parent
ROUTES = {
    '/apis/apps/v1/namespaces/infra-lab/deployments/lesson': 'Deployment',
    '/api/v1/namespaces/infra-lab/services/lesson': 'Service',
}


def manifest():
    source = (LAB.parent / '01-kubectl与API请求.md').read_text(encoding='utf-8')
    marker = chr(96) * 3
    return source.split(marker+'yaml\n', 1)[1].split('\n'+marker, 1)[0] + '\n'


def discovery():
    version = {'groupVersion': 'apps/v1', 'version': 'v1'}
    apps = dict(name='apps', versions=[version], preferredVersion=version)
    def group(name, plural, kind):
        return dict(kind='APIResourceList', apiVersion='v1', groupVersion=name,
                    resources=[dict(name=plural, singularName=kind.lower(), kind=kind,
                                    namespaced=True, verbs=['get', 'create', 'patch'])])
    return {
        '/api': dict(kind='APIVersions', apiVersion='v1', versions=['v1']),
        '/apis': dict(kind='APIGroupList', apiVersion='v1', groups=[apps]),
        '/api/v1': group('v1', 'services', 'Service'),
        '/apis/apps/v1': group('apps/v1', 'deployments', 'Deployment'),
    }


class DemoAPI(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def respond(self, code, body):
        content = json.dumps(body).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        item = discovery().get(urlsplit(self.path).path)
        self.respond(200 if item else 404, item or {})

    def do_PATCH(self):
        target = urlsplit(self.path)
        args = parse_qs(target.query)
        length = int(self.headers.get('Content-Length', 0))
        if (target.path not in ROUTES or args.get('dryRun') != ['All']
                or args.get('fieldManager') != ['infra-lesson']
                or self.headers.get_content_type() != 'application/apply-patch+yaml'
                or not 0 < length <= 32768):
            self.respond(400, {})
            return
        # 本例客户端用JSON编码传输，JSON属于YAML的子集。
        try:
            obj = json.loads(self.rfile.read(length))
            valid = (obj['kind'] == ROUTES[target.path] and obj['metadata']['name'] == 'lesson'
                     and obj['metadata']['namespace'] == 'infra-lab')
        except (ValueError, TypeError, KeyError):
            valid = False
        if not valid:
            self.respond(400, {})
            return
        self.server.seen.append((target.path, obj))
        self.respond(200, obj)


def observe():
    binary = shutil.which('kubectl')
    if not binary:
        raise RuntimeError('未找到kubectl，可用第01节的两条记录在纸上推演')
    binary = str(Path(binary).resolve())
    with tempfile.TemporaryDirectory(dir=LAB) as folder, HTTPServer(('127.0.0.1', 0), DemoAPI) as api:
        api.seen = []
        root = Path(folder)
        address = 'http://127.0.0.1:' + str(api.server_port)
        config = dict(apiVersion='v1', kind='Config',
                      clusters=[dict(name='demo', cluster=dict(server=address))],
                      contexts=[dict(name='demo', context=dict(cluster='demo', user='demo'))],
                      users=[dict(name='demo', user={})])
        config['current-context'] = 'demo'
        config_path = root / 'demo-config'
        config_path.write_text(json.dumps(config))
        thread = Thread(target=api.serve_forever, kwargs={'poll_interval': 0.05}, daemon=True)
        thread.start()
        try:
            run = subprocess.run(
                [binary, '--kubeconfig', str(config_path), '--context=demo', '--server', address,
                 '--cache-dir', str(root/'cache'), '--request-timeout=5s', 'apply',
                 '--server-side', '--field-manager=infra-lesson', '--dry-run=server',
                 '--validate=false', '-f', '-'],
                env={'HOME':folder,'KUBECONFIG':str(config_path),'PATH':'/usr/bin:/bin'},
                cwd=folder, input=manifest(), text=True, capture_output=True, timeout=20)
        finally:
            api.shutdown()
            thread.join()
        if run.returncode or sorted(p for p,_ in api.seen) != sorted(ROUTES):
            raise RuntimeError('未观察到约定的两项申请。请先核对本机kubectl版本与本课的模拟接口范围。')
        return api.seen


if __name__ == '__main__':
    for route, obj in observe():
        print('PATCH', route, '→', obj['kind'])
    print('两次请求均带有 fieldManager=infra-lesson 和 dryRun=All。模拟端未持久化。')
