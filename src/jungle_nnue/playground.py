"""Local human play and saved-game replay using frozen rules and model exports."""
from dataclasses import dataclass, field
import copy
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
from urllib.parse import parse_qs, urlsplit
import uuid

from .engine.game import Game
from .engine.profiles import SearchProfile
from .engine.depth_match import deep_accepted
from .engine.rules import Move, Position, adjudicate, initial_position, legal_moves
from .engine.search import search
from .engine.optimized_search import ALGORITHM as OPTIMIZED_ALGORITHM, search as optimized_search
from .engine.verification import replay, independent_play
from .playground_opponents import CandidateModels, LABELS, MIXED_TERRA_H512, M1_TERRA, NATIVE
from .restart_matches import _binding, _write
from .data.development import sha256_file
from .playground_agent import ANIMALS, compact_position, compact_state, move_text
from . import playground_simd

THINK_TIMES_MS = (100, 500, 1000, 3000)


class Conflict(ValueError):
    pass


@dataclass
class Session:
    id: str
    model: str
    human_side: int
    depth: int | None
    game: Game
    search_mode: str = 'depth'
    think_time_ms: int | None = None
    base_plies: int = 0
    revision: int = 0
    last_search: dict | None = None
    decisions: list = field(default_factory=list)
    origin: dict | None = None
    native_settings: dict | None = None
    resignation: dict | None = None
    search_backend: str = 'python'
    simd_identity: dict | None = None


class Playground:
    def __init__(self, root, loader=None, archive=None):
        self.root = Path(root)
        self.loader = loader or CandidateModels(self.root)
        self.archive = archive or self.root / 'artifacts/runs/playground'
        self.sessions = {}
        self.lock = threading.RLock()

    def options(self):
        return {'models': [{'id': k, 'label': v, 'kind': 'native' if k in NATIVE else 'student',
                            'description': ('完整两阶段推荐，root64；每手最多等待60秒。' if k.startswith('Dandelion-')
                                            else '原生手工引擎；档位由对手名称固定。' if k.startswith('Misty-')
                                            else '混合训练选点 18,432 步；94,970 条 BrainKing＋100,000 条 NPZ。' if k == MIXED_TERRA_H512
                                            else 'M1 G8-L 研究权重，可选 V2-1、增量哈希及专项窗口。' if k == M1_TERRA
                                            else '冻结种子1729；数据量指补充重启局面，另含6134自然局面。')}
                           for k, v in LABELS.items()],
                'search_depths': [2, 4], 'think_times_ms': list(THINK_TIMES_MS),
                'search_backends': [{'id':'python', 'label':'原版'},
                                    {'id':playground_simd.BACKEND, 'label':'SIMD实验版',
                                     'model':MIXED_TERRA_H512, 'search_mode':'time'},
                                    {'id':playground_simd.VECTOR, 'label':'V2-1 · AVX2',
                                     'models':[MIXED_TERRA_H512,M1_TERRA], 'search_mode':'time'},
                                    {'id':playground_simd.HASH,'label':'V2-3 · 增量哈希',
                                     'models':[MIXED_TERRA_H512,M1_TERRA],'search_mode':'time'},
                                    {'id':playground_simd.WINDOW,'label':'V2-3 · M1专项窗口',
                                     'models':[M1_TERRA],'search_mode':'time'}],
                'rules': {'max_plies': 400, 'max_no_capture': 200}}

    @staticmethod
    def search_settings(session):
        if session.native_settings is not None:
            return session.native_settings
        timed = session.search_mode == 'time'
        profile = SearchProfile('play', session.search_backend,
                                time_ms=session.think_time_ms if timed else None,
                                depth=None if timed else session.depth)
        settings = dict(search_mode=session.search_mode, think_time_ms=session.think_time_ms,
                        search_profile=profile.as_dict(), limits=profile.limits,
                        search_algorithm=OPTIMIZED_ALGORITHM if timed else 'legacy_iterative_alpha_beta_v1')
        if profile.backend in playground_simd.SIMD_BACKENDS:
            settings.update(search_backend=profile.backend, search_algorithm=playground_simd.ALGORITHM,
                            native_identity=copy.deepcopy(session.simd_identity))
        return settings

    def replay_index(self):
        base = self.root / 'artifacts/runs/dandelion-matches/v1'
        source = base / 'result.json'
        if not source.exists():
            source = base / 'partial.json'
        if not source.exists():
            return {}
        rows = json.loads(source.read_text())['games']
        return {r['id']: r for r in rows if r['complete']}

    @staticmethod
    def replay_label(row):
        return (f"{row['condition'].replace('-R10', '')} · 种子 {row['seed']} · "
                f"开局 {row['opening_index'] + 1} · 模型{'先' if row['swap'] == 0 else '后'}手")

    def replays(self):
        rows = self.replay_index()
        return {'games': [{'id': r['id'], 'label': self.replay_label(r), 'result': r['result'],
                          'student': r['student'], 'opening_index': r['opening_index'],
                          'seed': r['seed'], 'final_ply': r['turns'] + 16} for r in rows.values()],
                'total': len(rows)}

    def replay(self, identifier):
        row = self.replay_index().get(identifier)
        if row is None:
            raise ValueError('棋谱不存在或尚未完成')
        record = json.loads(_binding(self.root, row).read_text())
        states = replay(record['log'])
        return {'id': identifier, 'label': self.replay_label(row), 'positions': states,
                'moves': record['log']['moves'], 'result': record['result'], 'opening_plies': 16,
                'players': {'black': record['black'], 'white': record['white']}}

    def new(self, payload):
        if (payload.get('purpose', 'play') != 'play' or payload.get('policy', 'best') != 'best'
                or any(key in payload for key in ('seed','nodes','search_profile'))):
            raise ValueError('棋牌室仅支持实战模式，不能传入实验配置')
        name = payload.get('model'); side = payload.get('human_side', 1); depth = payload.get('depth', 2)
        mode = payload.get('search_mode', 'depth'); think_time = payload.get('think_time_ms')
        backend = payload.get('search_backend', 'python')
        if backend not in ('python', *playground_simd.SIMD_BACKENDS):
            raise ValueError('请选择有效搜索后端')
        if name == M1_TERRA and (backend not in (playground_simd.VECTOR,playground_simd.HASH,playground_simd.WINDOW) or mode != 'time'):
            raise ValueError('M1 请选择新版限时搜索')
        if backend in playground_simd.SIMD_BACKENDS and name != M1_TERRA and (name != MIXED_TERRA_H512 or mode != 'time'):
            raise ValueError('SIMD实验版仅支持混合H0模型按时思考')
        if name not in LABELS or type(side) is not int or side not in (1, -1):
            raise ValueError('模型或执子方无效')
        native = name in NATIVE
        if native:
            mode, depth, think_time = 'native', None, None
        elif mode not in ('depth', 'time'):
            raise ValueError('请选择固定层数或按时思考')
        if mode == 'time':
            if type(think_time) is not int or think_time not in THINK_TIMES_MS:
                raise ValueError('思考时间请选择100、500、1000或3000毫秒')
            depth = 64  # The time budget controls play; this is only the safety depth cap.
        elif not native:
            if type(depth) is not int or depth not in (2, 4):
                raise ValueError('请选择两层或四层搜索')
            if think_time is not None:
                raise ValueError('固定层数模式无需思考时间')
        opponent = self.loader(name)  # Validate frozen assets before creating a session.
        native_settings = ({'search_mode': 'native', 'think_time_ms': None,
                            'search_algorithm': opponent.kind, 'limits': opponent.limits} if native else None)
        simd_identity = None
        if backend in playground_simd.SIMD_BACKENDS:
            simd_identity = playground_simd.validate_backend(self.root, backend, 'M1' if name == M1_TERRA else 'H0')
        game = Game(initial_position()); origin = None
        if payload.get('replay_id') is not None:
            source = self.replay(payload['replay_id']); index = payload.get('replay_index')
            if type(index) is not int or not 0 <= index < len(source['positions']):
                raise ValueError('回放步数无效')
            for row in source['moves'][:index]:
                game.push(Move(*row['move']))
            if adjudicate(game.position) is not None:
                raise ValueError('终局无法接手，请退回前一步')
            side = game.position.side
            origin = {'replay': source['id'], 'index': index}
        identifier = uuid.uuid4().hex
        session = Session(identifier, name, side, depth, game, search_mode=mode,
                          think_time_ms=think_time, base_plies=len(game.moves), origin=origin,
                          native_settings=native_settings, search_backend=backend, simd_identity=simd_identity)
        # Archive all games; retain only a bounded number of active browser sessions.
        if len(self.sessions) >= 32:
            self.sessions.pop(next(iter(self.sessions)))
        self.sessions[identifier] = session
        self.save(session)
        return self.state(session)

    def checked(self, payload):
        session = self.sessions.get(payload.get('id'))
        if session is None:
            raise ValueError('对局已失效，请重新开局')
        if type(payload.get('revision')) is not int or payload['revision'] != session.revision:
            raise Conflict('棋盘已更新，请勿重复提交同一步')
        return session

    def state_by_id(self, identifier):
        session = self.sessions.get(identifier)
        if session is None:
            raise ValueError('对局已失效，请重新开局')
        return self.state(session)

    def agent_replay(self, identifier, index):
        source = self.replay(identifier)
        if type(index) is not int or not 0 <= index < len(source['positions']):
            raise ValueError('回放步数无效')
        p = Position.from_dict(source['positions'][index]); outcome = adjudicate(p)
        return {'schema':'jungle-agent-replay-v1','id':identifier,'index':index,
                'final_ply':len(source['moves']),'players':source['players'],
                **compact_position(p.to_dict()),
                'legal_moves':[move_text(m.to_list()) for m in legal_moves(p)],
                'last_move':None if index==0 else move_text(source['moves'][index-1]['move']),
                'result':None if outcome is None else outcome.to_dict(),
                'final_result':source['result']}

    def move(self, payload):
        session = self.checked(payload); p = session.game.position
        if p.side != session.human_side or adjudicate(p) is not None or session.resignation:
            raise ValueError('现在不是你的回合，或对局已经结束')
        pair = payload.get('move')
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError('请选择起点和终点')
        move = Move(*pair)
        if move not in legal_moves(p):
            raise ValueError('这一步不符合当前规则')
        expected = independent_play(p.to_dict(), pair)
        session.game.push(move)
        if session.game.position.to_dict() != expected:
            raise RuntimeError('independent human transition differs')
        session.revision += 1; session.last_search = None
        session.decisions.append({'actor': 'human', 'ply_before': p.ply, 'move': pair})
        self.save(session)
        return self.state(session)

    def ai(self, payload):
        session = self.checked(payload); p = session.game.position
        if p.side == session.human_side or adjudicate(p) is not None or session.resignation:
            raise ValueError('现在无需模型落子')
        # Preserve historical depth modes; optimized search has a separate identity.
        settings = self.search_settings(session)
        if session.native_settings is not None:
            return self.native_ai(session, settings)
        if session.search_backend in playground_simd.SIMD_BACKENDS:
            return self.simd_ai(session, settings)
        search_fn = optimized_search if session.search_mode == 'time' else search
        result = search_fn(p, self.loader(session.model), **settings['limits'])
        if result.completed_depth == 0 or result.move is None:
            raise ValueError('本次思考未完成一层搜索，请重试')
        if session.search_mode == 'depth' and session.depth == 2 and not deep_accepted(result, 2):
            raise ValueError('本次未完成两层搜索，请重试')
        if result.move not in legal_moves(p):
            raise RuntimeError('AI search returned an illegal move')
        expected = independent_play(p.to_dict(), result.move.to_list())
        session.game.push(result.move)
        if session.game.position.to_dict() != expected:
            raise RuntimeError('independent AI transition differs')
        session.revision += 1; session.last_search = {**result.to_dict(), **settings}
        session.decisions.append({'actor': 'model', 'ply_before': p.ply,
                                  **settings, 'search': result.to_dict()})
        self.save(session)
        return self.state(session)

    def simd_ai(self, session, settings):
        p = session.game.position
        try:
            result, decision, response_seconds = playground_simd.choose(
                self.root, p, session.think_time_ms, session.simd_identity,
                backend=session.search_backend, name='M1' if session.model==M1_TERRA else 'H0')
        except (TimeoutError, InterruptedError, RuntimeError, OSError) as exc:
            raise ValueError('SIMD工作进程未完成，棋盘未落子；可以重试') from exc
        move = Move(*result['move'])
        if move not in legal_moves(p):
            raise ValueError('SIMD返回非法着，棋盘未落子')
        expected = independent_play(p.to_dict(), move.to_list())
        session.game.push(move)
        if session.game.position.to_dict() != expected:
            session.game.pop()
            raise RuntimeError('independent SIMD transition differs')
        session.revision += 1
        session.last_search = {**result, **settings, 'response_seconds':response_seconds}
        session.decisions.append({'actor':'model', 'ply_before':p.ply, **settings,
                                  'search':result, 'native_identity':decision['native_identity'],
                                  'response_seconds':response_seconds})
        self.save(session)
        return self.state(session)

    def native_ai(self, session, settings):
        p = session.game.position
        folder = self.archive / 'native' / session.id / uuid.uuid4().hex
        try:
            result = self.loader(session.model).choose(session.game, folder)
        except TimeoutError as exc:
            raise ValueError('外部引擎响应超时，棋盘未落子；可以重试') from exc
        if result['resigned']:
            if result['move'] is not None:
                raise ValueError('认输响应不应附带落子')
            session.resignation = {'side': p.side, 'ply': p.ply}
        else:
            move = Move(*result['move'])
            if move not in legal_moves(p):
                raise ValueError('外部引擎返回非法着，棋盘未落子')
            expected = independent_play(p.to_dict(), move.to_list())
            session.game.push(move)
            if session.game.position.to_dict() != expected:
                raise RuntimeError('independent native transition differs')
        evidence = {'path': (folder / 'response.json').relative_to(self.root).as_posix()}
        evidence['sha256'] = sha256_file(folder / 'response.json')
        session.revision += 1; session.last_search = {**result, **settings}
        session.decisions.append({'actor': 'native', 'ply_before': p.ply, **settings,
                                  'search': result, 'evidence': evidence})
        self.save(session)
        return self.state(session)

    def undo(self, payload):
        session = self.checked(payload)
        if session.resignation:
            session.resignation = None; session.decisions.pop()
            session.revision += 1; session.last_search = None
            self.save(session)
            return self.state(session)
        floor = session.base_plies + (1 if session.human_side == -1 and not session.origin else 0)
        if len(session.game.moves) <= floor:
            raise ValueError('已经回到本次开局位置')
        session.game.pop()
        if session.decisions:
            session.decisions.pop()
        if len(session.game.moves) > session.base_plies and session.game.position.side != session.human_side:
            session.game.pop()
            if session.decisions:
                session.decisions.pop()
        session.revision += 1; session.last_search = None
        self.save(session)
        return self.state(session)

    def export(self, identifier):
        session = self.sessions.get(identifier)
        if session is None:
            raise ValueError('对局已失效')
        source = getattr(self.loader, 'cfg', {}).get('players', {}).get(session.model)
        return {'schema': 'jungle-human-play-v1', 'id': session.id, 'model': session.model,
                'frozen_player': source, 'human_side': session.human_side, 'depth': session.depth,
                **self.search_settings(session),
                'revision': session.revision, 'origin': session.origin,
                'resignation': copy.deepcopy(session.resignation),
                'log': session.game.to_dict(), 'decisions': copy.deepcopy(session.decisions),
                'formal_experiment': False}

    def save(self, session):
        self.archive.mkdir(parents=True, exist_ok=True)
        _write(self.archive / (session.id + '.json'), self.export(session.id))

    def state(self, session):
        game = session.game; p = game.position; outcome = adjudicate(p)
        result = outcome.to_dict() if outcome else None
        if session.resignation:
            result = {'winner': -session.resignation['side'], 'reason': 'teacher_resignation'}
        if result:
            wld = ([0., 0., 1.] if result['winner'] == 0 else
                   [1., 0., 0.] if result['winner'] == session.human_side else [0., 1., 0.])
        elif session.native_settings is None:
            values = self.loader(session.model).probabilities(p)
            wld = list(values if p.side == session.human_side else (values[1], values[0], values[2]))
        else:
            wld = None
        history = [{'ply': before.ply + 1, 'move': move.to_list(), 'piece': before.board[move.source]}
                   for before, move in zip(game.positions, game.moves)]
        return {'id': session.id, 'revision': session.revision, 'model': session.model,
                'human_side': session.human_side, 'depth': session.depth, 'position': p.to_dict(),
                **self.search_settings(session),
                'legal_moves': [m.to_list() for m in legal_moves(p)], 'result': result,
                'needs_ai': result is None and p.side != session.human_side,
                'can_undo': bool(session.resignation) or len(game.moves) > session.base_plies + (1 if session.human_side == -1 and not session.origin else 0),
                'last_move': game.moves[-1].to_list() if game.moves else None,
                'last_search': session.last_search, 'history': history, 'human_wld': wld}


def handler_for(service, html):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, value, content_type='application/json; charset=utf-8'):
            body = value.encode() if isinstance(value, str) else json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(status)
            self.send_header('Content-Type', content_type); self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store'); self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers(); self.wfile.write(body)

        def trusted_origin(self):
            hosts = {f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}'}
            origin = self.headers.get('Origin')
            return self.headers.get('Host') in hosts and (origin is None or origin in {'http://' + h for h in hosts})

        def do_GET(self):
            if not self.trusted_origin():
                self.reply(403, {'error': '仅供本机页面访问'}); return
            parsed = urlsplit(self.path); query = parse_qs(parsed.query)
            try:
                with service.lock:
                    if parsed.path == '/':
                        self.reply(200, html.read_text(), 'text/html; charset=utf-8'); return
                    if parsed.path == '/api/options':
                        value = service.options()
                    elif parsed.path == '/api/replays':
                        value = service.replays()
                    elif parsed.path == '/api/replay':
                        value = service.replay(query.get('id', [''])[0])
                    elif parsed.path == '/api/export':
                        value = service.export(query.get('id', [''])[0])
                    elif parsed.path in ('/api/state', '/api/agent/state'):
                        value = service.state_by_id(query.get('id', [''])[0])
                        if parsed.path.startswith('/api/agent/'):
                            value = compact_state(value)
                    elif parsed.path == '/api/agent/options':
                        value = {**service.options(),'schema':'jungle-agent-options-v1',
                                 'coordinates':'A9=0; D9=white den; D1=black den; black=1, white=-1',
                                 'animals':list(ANIMALS)}
                    elif parsed.path == '/api/agent/replays':
                        offset = int(query.get('offset',['0'])[0]); limit = int(query.get('limit',['8'])[0])
                        if offset < 0 or not 1 <= limit <= 32:
                            raise ValueError('offset须非负，limit须在1～32之间')
                        source = service.replays()
                        value = {'total':source['total'],'offset':offset,'limit':limit,
                                 'games':[{k:r[k] for k in ('id','label','result')} for r in source['games'][offset:offset+limit]]}
                    elif parsed.path == '/api/agent/replay':
                        value = service.agent_replay(query.get('id',[''])[0],int(query.get('ply',['16'])[0]))
                    else:
                        self.reply(404, {'error': '页面不存在'}); return
                self.reply(200, value)
            except (ValueError, KeyError) as error:
                self.reply(400, {'error': str(error)})
            except OSError:
                self.reply(503, {'error': '所需本地模型或棋谱文件不可用，请检查启动终端'})
                raise

        def do_POST(self):
            if not self.trusted_origin() or self.headers.get_content_type() != 'application/json':
                self.reply(403, {'error': '仅接受本机页面的 JSON 请求'}); return
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 16384:
                    raise ValueError('请求长度无效')
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict):
                    raise ValueError('请求格式无效')
                actions = {'/api/new': service.new, '/api/move': service.move,
                           '/api/ai': service.ai, '/api/undo': service.undo}
                actions.update({'/api/agent/'+key.rsplit('/',1)[1]:value for key,value in list(actions.items())})
                action = actions.get(self.path)
                if action is None:
                    self.reply(404, {'error': '操作不存在'}); return
                with service.lock:
                    value = action(payload)
                    if self.path.startswith('/api/agent/'):
                        value = compact_state(value)
                self.reply(200, value)
            except Conflict as error:
                self.reply(409, {'error': str(error)})
            except (ValueError, TypeError, KeyError) as error:
                self.reply(400, {'error': str(error)})
            except OSError:
                self.reply(503, {'error': '本地模型或存档文件不可用，请检查启动终端'})
                raise

        def log_message(self, fmt, *args):
            print(datetime.now(timezone.utc).isoformat(), fmt % args, flush=True)
    return Handler


def serve(root, port=8765):
    root = Path(root); service = Playground(root)
    html = root / 'web/playground/index.html'
    if not html.is_file():
        raise ValueError('棋盘页面尚未安装')
    server = ThreadingHTTPServer(('127.0.0.1', port), handler_for(service, html))
    print(f'斗兽棋 · 本地试下：http://127.0.0.1:{server.server_port}', flush=True)
    print('关闭此终端或按 Ctrl+C 停止。棋谱保存在 artifacts/runs/playground/。', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
