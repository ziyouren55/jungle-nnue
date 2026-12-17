"""Compact board views and a standard-library client for the local playground."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

AGENT_STATE_SCHEMA = 'jungle-agent-state-v1'
ANIMALS = ('rat', 'cat', 'dog', 'wolf', 'leopard', 'tiger', 'lion', 'elephant')


def coordinate(square):
    if type(square) is not int or not 0 <= square < 63:
        raise ValueError('格子索引必须为0～62整数')
    return chr(65 + square % 7) + str(9 - square // 7)


def parse_move(text):
    match = re.fullmatch(r'([A-G])([1-9])-([A-G])([1-9])', text.strip().upper())
    if match is None:
        raise ValueError('走法格式为A3-A4，列A～G、行1～9')
    a, b, c, d = match.groups()
    return [(9-int(b))*7+ord(a)-65, (9-int(d))*7+ord(c)-65]


def move_text(move):
    return coordinate(move[0]) + '-' + coordinate(move[1])


def compact_position(position):
    pieces = {'black': [], 'white': []}
    for square, piece in enumerate(position['board']):
        if piece:
            pieces['black' if piece > 0 else 'white'].append(ANIMALS[abs(piece)-1]+':'+coordinate(square))
    return {'turn': position['side'], 'ply': position['ply'], 'no_capture': position['no_capture'],
            'rules': position['rules'], 'pieces': pieces}


def compact_state(state):
    last = state['last_search']
    summary = None if last is None else {
        'algorithm': last['search_algorithm'],
        **{k: last[k] for k in ('completed_depth', 'nodes', 'seconds', 'value', 'stop_reason')},
        **{k: last[k] for k in ('score_cp', 'score_perspective', 'resigned') if k in last},
        'pv': [move_text(m) for m in last['pv']],
        **{k:last[k] for k in ('search_backend','native_identity','response_seconds') if k in last}}
    return {'schema': AGENT_STATE_SCHEMA,
            **{k: state[k] for k in ('id', 'revision', 'model', 'human_side', 'search_mode',
                                     'think_time_ms', 'limits', 'needs_ai', 'can_undo', 'result', 'human_wld')},
            **{k:state[k] for k in ('search_backend','native_identity') if k in state},
            **compact_position(state['position']),
            'legal_moves': [move_text(m) for m in state['legal_moves']],
            'last_move': None if state['last_move'] is None else move_text(state['last_move']),
            'search': summary}


class ClientError(ValueError):
    def __init__(self, value, status=None):
        self.value = value
        self.status = status
        super().__init__(value.get('error', '棋盘请求失败'))


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Client:
    def __init__(self, url='http://127.0.0.1:8765', timeout=75):
        parts = urlsplit(url)
        if (parts.scheme != 'http' or parts.hostname not in ('localhost', '127.0.0.1')
                or parts.username is not None or parts.password is not None
                or parts.path not in ('', '/') or parts.query or parts.fragment
                or parts.port is None or not 1 <= parts.port <= 65535):
            raise ValueError('地址必须为带端口的本机http地址，例如http://127.0.0.1:8765')
        self.url = url.rstrip('/')
        self.timeout = timeout
        self.opener = build_opener(ProxyHandler({}), _NoRedirect())

    def request(self, path, payload=None, query=None):
        url = self.url + path + ('?' + urlencode(query) if query else '')
        data = None if payload is None else json.dumps(payload, ensure_ascii=False, allow_nan=False).encode()
        req = Request(url, data=data, headers={'Content-Type': 'application/json'})
        try:
            with self.opener.open(req, timeout=self.timeout) as response:
                return json.load(response)
        except HTTPError as exc:
            try:
                value = json.loads(exc.read())
            except (ValueError, UnicodeError):
                value = {'error': '本机服务返回HTTP错误'}
            raise ClientError(value, exc.code) from exc
        except (URLError, TimeoutError) as exc:
            raise ClientError({'error': '无法连接棋盘或请求超时；请确认服务已启动。写入请求超时后先读取status，勿直接重发。'}) from exc
        except (json.JSONDecodeError, UnicodeError) as exc:
            raise ClientError({'error':'棋盘响应不完整；写入可能已经发生，请先读取status。'}) from exc

    def action(self, name, payload, reply=False):
        state = self.request('/api/agent/'+name, payload)
        if reply and state['needs_ai']:
            try:
                state = self.request('/api/agent/ai', {'id': state['id'], 'revision': state['revision']})
            except ClientError as exc:
                raise ClientError({**exc.value, 'first_action_applied': True,
                                   'state_before_ai_request': state, 'refresh_status_before_retry': True}, exc.status) from exc
        return state

    def export(self, identifier, output):
        output = Path(output).expanduser()
        if output.exists():
            raise ValueError('导出目标已存在，请使用新文件名')
        record = self.request('/api/export', query={'id': identifier})
        data = (json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False)+'\n').encode()
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open('xb') as stream:
            stream.write(data)
        return {'path': str(output.resolve()), 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest(),
                'plies': len(record['log']['moves']), 'formal_experiment': record['formal_experiment']}


def main(argv=None):
    parser = argparse.ArgumentParser(description='精简JSON棋盘接口；复用本机服务，无需浏览器。')
    parser.add_argument('--url', default='http://127.0.0.1:8765')
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('options')
    replays = sub.add_parser('replays')
    replays.add_argument('--offset', type=int, default=0); replays.add_argument('--limit', type=int, default=8)
    replay = sub.add_parser('replay')
    replay.add_argument('--id', required=True); replay.add_argument('--ply', type=int, default=16)
    new = sub.add_parser('new')
    new.add_argument('--model', default='P-H128-R10-seed1729', help='对手ID；运行options查看本机列表')
    new.add_argument('--human-side', type=int, choices=(1,-1), default=1)
    budget = new.add_mutually_exclusive_group()
    budget.add_argument('--time-ms', type=int, choices=(100,500,1000,3000), default=1000)
    budget.add_argument('--depth', type=int, choices=(2,4))
    new.add_argument('--replay-id'); new.add_argument('--replay-ply', type=int)
    new.add_argument('--reply', action='store_true')
    new.add_argument('--backend', choices=('python','simd-f64','simd-v21','simd-v23','simd-v23-window'), default='python')
    status = sub.add_parser('status'); status.add_argument('--id', required=True)
    for command in ('move','ai','undo'):
        action = sub.add_parser(command); action.add_argument('--id', required=True)
        action.add_argument('--revision', type=int, required=True)
        if command == 'move':
            action.add_argument('--move', required=True); action.add_argument('--reply', action='store_true')
    export = sub.add_parser('export')
    export.add_argument('--id', required=True); export.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        client = Client(args.url)
        if args.command == 'options':
            value = client.request('/api/agent/options')
        elif args.command == 'replays':
            value = client.request('/api/agent/replays', query={'offset':args.offset,'limit':args.limit})
        elif args.command == 'replay':
            value = client.request('/api/agent/replay', query={'id':args.id,'ply':args.ply})
        elif args.command == 'status':
            value = client.request('/api/agent/state', query={'id':args.id})
        elif args.command == 'new':
            if (args.replay_id is None) != (args.replay_ply is None):
                raise ValueError('接手时同时提供--replay-id和--replay-ply')
            payload = {'model':args.model, 'human_side':args.human_side}
            if args.backend != 'python':
                payload['search_backend'] = args.backend
            payload.update({'search_mode':'depth','depth':args.depth} if args.depth is not None else
                           {'search_mode':'time','think_time_ms':args.time_ms})
            if args.replay_id is not None:
                payload.update({'replay_id':args.replay_id,'replay_index':args.replay_ply})
            value = client.action('new',payload,args.reply)
        elif args.command == 'export':
            value = client.export(args.id,args.output)
        else:
            payload = {'id':args.id,'revision':args.revision}
            if args.command == 'move':payload['move'] = parse_move(args.move)
            value = client.action(args.command,payload,getattr(args,'reply',False))
    except (ValueError, OSError) as exc:
        value = exc.value if isinstance(exc,ClientError) else {'error':str(exc)}
        if isinstance(exc,ClientError) and exc.status is not None:value = {'http_status':exc.status,**value}
        print(json.dumps(value,ensure_ascii=False,separators=(',',':')),file=sys.stderr)
        return 1
    if isinstance(value,dict) and value.get('schema') == AGENT_STATE_SCHEMA:
        value = {**value,'view_url':client.url+'/?session='+value['id']}
    print(json.dumps(value,ensure_ascii=False,separators=(',',':'),allow_nan=False))
    return 0
