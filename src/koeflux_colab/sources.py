# Input sources: Drive, single file, authorized URLs, playlists.
from pathlib import Path
import hashlib
import os
import ipaddress
import re
import shutil
import unicodedata
from urllib.parse import urlsplit, urlunsplit

MEDIA_EXTENSIONS = frozenset({
    '.mp3', '.wav', '.m4a', '.flac', '.ogg', '.oga', '.opus', '.aac',
    '.wma', '.aiff', '.aif', '.mp4', '.mov', '.avi', '.wmv', '.mkv',
    '.flv', '.webm', '.m4v', '.ts', '.mpeg', '.mpg', '.m4b', '.mka',
})

def _local_root(value):
    """Resolve explicitly configured local paths, never URL/UNC destinations."""
    raw = str(value or "").strip()
    if (not raw or "://" in raw or raw.lower().startswith(("file:", "data:")) or
            raw.startswith(("//", "\\\\")) or any(ord(c) < 32 for c in raw)):
        raise ValueError("ローカルフォルダを指定してください。URLやネットワーク共有は利用できません。")
    path = Path(raw).expanduser().resolve()
    if str(path).startswith(("//", "\\\\")):
        raise ValueError("ネットワーク共有は利用できません。")
    if path.exists() and not path.is_dir():
        raise ValueError("フォルダを指定してください。")
    return path


def validate_io_config(config):
    """Call before creating directories, installing extras, or contacting URLs."""
    roots = {}
    for key in ("input_dir", "output_dir"):
        if key in config:
            roots[key] = _local_root(config[key])
    if config.get("enable_gemini", config.get("gemini_enabled", False)) is True:
        roots["gemini_dir"] = _local_root(config.get("gemini_dir"))
    if config.get("preserve_downloads", config.get("preserve_download", False)) is True:
        default = roots["input_dir"].parent / "downloaded_audio" if "input_dir" in roots else None
        roots["download_dir"] = _local_root(config.get("download_dir") or default)
    for i, (ka, a) in enumerate(roots.items()):
        for kb, b in list(roots.items())[i+1:]:
            if a == b or a.is_relative_to(b) or b.is_relative_to(a):
                raise ValueError(f"{ka} と {kb} は重複しない別々のフォルダを指定してください。")
    mode = config.get("input_mode", "drive_all")
    if mode in ("url", "playlist", "url_single", "url_playlist"):
        if config.get("authorized_url") is not True:
            raise ValueError("許可された音声・動画であることの確認が必要です。")
        _source_url(config.get("video_url"))
    return roots


def safe_job_title(job):
    """Untrusted remote metadata may contain control codes or signed URLs."""
    title = unicodedata.normalize("NFC", str(job.get("title") or job.get("stem") or "media"))
    title = re.sub(r"https?://[^\s<>]+", "[URL redacted]", title, flags=re.I)
    title = "".join(" " if unicodedata.category(ch).startswith("C") else ch for ch in title)
    return title.strip()[:300] or "media"


class _QuietYDLLogger:
    # yt-dlp messages can contain signed CDN URLs, cookies or response headers.
    # Only our own sanitized status messages leave this module.
    def debug(self, message): pass
    def info(self, message): pass
    def warning(self, message): pass
    def error(self, message): pass


def _source_slug(value, limit=100):
    clean = unicodedata.normalize('NFC', str(value))
    clean = re.sub(r'[\x00-\x1f\x7f<>:"/\\|?*]', '_', clean).strip(' .')
    # Bound UTF-8 length so paths also fit Linux/Drive byte limits.
    clean = clean[:limit]
    while len(clean.encode('utf-8')) > 160:
        clean = clean[:-1]
    clean = clean.rstrip(' .') or 'media'
    # Reserved DOS device prefixes are unsafe even when a hash/suffix is appended.
    if re.fullmatch(r'(?i:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])', clean.split('.',1)[0]):
        clean = '_' + clean
    return clean

def _source_url(value):
    value = str(value or '').strip()
    if any(ord(ch) < 32 or ch.isspace() for ch in value) or '\\' in value:
        raise ValueError('URLに空白・制御文字・バックスラッシュを含めないでください。')
    try:
        parts = urlsplit(value)
    except ValueError:
        raise ValueError("不正なURL形式です。") from None
    if parts.scheme.lower() not in ('http', 'https') or not parts.hostname:
        raise ValueError('http:// または https:// のURLを指定してください。')
    if parts.username is not None or parts.password is not None:
        raise ValueError('認証情報を含むURLには対応していません。')
    host = parts.hostname.lower().rstrip('.')
    try:
        port = parts.port
    except ValueError:
        raise ValueError('不正なURLポートです。') from None
    if "%" in parts.netloc or not host or any(unicodedata.category(ch).startswith("C") for ch in parts.netloc):
        raise ValueError('不正なURLホストです。')
    if host in ('localhost', 'localhost.localdomain') or host.endswith(('.local','.localhost','.internal','.home.arpa')):
        raise ValueError('ローカルネットワークのURLには対応していません。')
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        # Reject alternate textual IPv4 forms interpreted inconsistently by HTTP libraries.
        if "." not in host or re.fullmatch(r"(?:0x[0-9a-f]+|[0-9]+)(?:\.(?:0x[0-9a-f]+|[0-9]+))*", host):
            raise ValueError('非公開または曖昧なURLホストには対応していません。')
        try:
            ascii_host = host.encode("idna").decode("ascii")
        except UnicodeError:
            raise ValueError('不正なURLホストです。') from None
        if not re.fullmatch(r"[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+", ascii_host):
            raise ValueError('不正なURLホストです。')
    else:
        if not addr.is_global:
            raise ValueError('非公開ネットワークのURLには対応していません。')
    return urlunsplit((parts.scheme.lower(), parts.netloc, parts.path, parts.query, ''))

def _source_hash(value):
    return hashlib.sha256(value.encode('utf-8')).hexdigest()[:12]

def _drive_source_job(path, input_dir):
    path = Path(path)
    if path.is_symlink() or not path.resolve().is_relative_to(input_dir.resolve()):
        raise ValueError('入力フォルダ外のファイルには対応していません。')
    if not path.is_file() or path.suffix.lower() not in MEDIA_EXTENSIONS:
        raise ValueError('対応する音声・動画ファイルではありません。')
    ident = 'drive:' + path.name
    stat = path.stat()
    stem = _source_slug(path.name) + '-' + _source_hash(ident)
    return {'kind': 'drive', 'path': path, 'url': '', 'title': safe_job_title({'title': path.name}),
            'stem': stem, 'id': ident, 'key': ident, 'source': 'drive', 'output_stem': stem, 'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns}

def _url_source_job(entry, fallback_url='', provider=''):
    if not isinstance(entry, dict):
        raise ValueError('動画情報を取得できませんでした。')
    url = entry.get('webpage_url') or entry.get('original_url') or entry.get('url') or fallback_url
    extractor = str(entry.get('extractor_key') or entry.get('ie_key') or entry.get('extractor') or provider or '')
    remote_id = str(entry.get('id') or '')
    # The flat YouTube playlist extractor can return only a video ID.
    if url and not str(url).startswith(('http://', 'https://')) and extractor.lower().startswith('youtube'):
        token = remote_id or str(url)
        if re.fullmatch(r'[A-Za-z0-9_-]{11}', token):
            url = 'https://www.youtube.com/watch?v=' + token
    url = _source_url(url)
    # Avoid deduplicating different providers sharing the same ID.
    provider_key = extractor.lower().split(':', 1)[0]
    ident = ('url:' + provider_key + ':' + remote_id
             if re.fullmatch(r'[A-Za-z0-9_.-]{1,128}',remote_id) and re.fullmatch(r'[A-Za-z0-9_.-]{1,80}',provider_key) and provider_key != 'generic'
             else 'url:sha256:' + hashlib.sha256(url.encode('utf-8')).hexdigest())
    title = safe_job_title({'title': entry.get('title') or remote_id or 'media'})
    stem = _source_slug(title) + '-' + _source_hash(ident)
    return {'kind': 'url', 'url': url, 'title': title, 'stem': stem,
            'id': ident, 'key': ident, 'source': 'url', 'output_stem': stem}

def _source_js_runtimes(url, warn=False):
    # yt-dlp EJS official runtimes: Deno >= 2.3 or Node >= 22.
    # Only local installed runtimes, never external challenge components/cookies.
    import subprocess
    options = {}
    for executable, minimum in (("deno", (2, 3)), ("node", (22, 0))):
        path = shutil.which(executable)
        if not path:
            continue
        try:
            answer = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=5, check=True)
            match = re.search(r"(\d+)\.(\d+)", answer.stdout.splitlines()[0])
            if match and tuple(map(int, match.groups())) >= minimum:
                options[executable] = {"path": path}
        except (OSError, subprocess.SubprocessError, IndexError):
            continue
    host = (urlsplit(url).hostname or "").lower()
    if warn and (host == "youtu.be" or host == "youtube.com" or host.endswith(".youtube.com")) and not options:
        print("注意: YouTubeの取得にはDeno 2.3以上またはNode 22以上が必要な場合があります。利用可能なランタイムが未検出です。取得失敗時は許可された音声ファイルをご用意ください。")
    return options

def discover_jobs(config):
    """Discover and order jobs; do not download media until materialization."""
    validate_io_config(config)
    mode = config.get('input_mode', 'drive_all')
    mode = {'drive_single': 'drive_one', 'url_single': 'url', 'url_playlist': 'playlist'}.get(mode, mode)
    if mode in ('drive_all', 'drive_one'):
        root = _local_root(config['input_dir'])
        if not root.is_dir():
            raise FileNotFoundError(f'入力フォルダがありません: {root}')
        if mode == 'drive_one':
            name = str(config.get('specific_filename', config.get('filename', ''))).strip()
            if not name or name in ('.', '..') or '/' in name or '\\' in name or ':' in name or any(ord(c)<32 for c in name):
                raise ValueError('ファイル名だけを指定してください（例: audio.wav）。')
            return [_drive_source_job(root / name, root)]
        paths = sorted(root.iterdir(), key=lambda p: (p.name.casefold(), p.name))
        return [_drive_source_job(p, root) for p in paths
                if p.is_file() and not p.is_symlink() and p.suffix.lower() in MEDIA_EXTENSIONS]
    if mode not in ('url', 'playlist'):
        raise ValueError('入力モードが不正です。')
    # Public/authorized content only. No cookies, authentication, DRM bypass, or geo overrides.
    if config.get('authorized_url') is not True:
        raise ValueError('許可された音声・動画の確認が必要です。')
    from yt_dlp import YoutubeDL
    url = _source_url(config.get('video_url'))
    limit = int(config.get('playlist_limit', 50))
    if mode == 'playlist' and not 1 <= limit <= 500:
        raise ValueError('プレイリストの最大件数は1～500です。')
    opts = {'quiet': True, 'no_warnings': True, 'logger': _QuietYDLLogger(), 'skip_download': True, 'noplaylist': mode != 'playlist',
            'socket_timeout': 20, 'retries': 2, 'extract_flat': 'in_playlist',
            'lazy_playlist': True, 'ignoreerrors': mode == 'playlist',
            'playlistend': limit if mode == 'playlist' else 1}
    opts["js_runtimes"] = _source_js_runtimes(url, warn=True)
    with YoutubeDL(opts) as ydl:
        try:
            info = ydl.extract_info(url, download=False)
        except Exception as exc:
            raise RuntimeError(f'URL情報取得失敗 ({type(exc).__name__})') from None
        if not info:
            raise RuntimeError('URLの情報を取得できませんでした。')
        if mode == 'url':
            if info.get('entries') is not None:
                raise ValueError('プレイリストはプレイリストモードで処理してください。')
            return [_url_source_job(info, url)]
        if info.get('entries') is None:
            return [_url_source_job(info, url)]
        import itertools
        jobs, seen = [], set()
        try:
            for index, entry in enumerate(itertools.islice(info['entries'], limit), 1):
                try:
                    job = _url_source_job(entry, provider=info.get('extractor_key', ''))
                    if job['id'] not in seen:
                        seen.add(job['id'])
                        jobs.append(job)
                except (ValueError, TypeError) as exc:
                    print(f'[playlist] {index}番目の項目をスキップ ({type(exc).__name__})')
        except Exception as exc:
            raise RuntimeError(f'プレイリスト情報取得失敗 ({type(exc).__name__})') from None
        if not jobs:
            raise RuntimeError('処理可能なプレイリスト項目がありません。')
        return jobs

def materialize_job(job, work_dir, config):
    """Return original local input, or download one authorized URL into a fresh run directory."""
    validate_io_config(config)
    if job['kind'] == 'drive':
        path = Path(job['path'])
        checked = _drive_source_job(path, _local_root(config['input_dir']))
        if (checked['id'] != job['id'] or checked['size'] != job.get('size') or
                checked['mtime_ns'] != job.get('mtime_ns')):
            raise ValueError('入力ファイル情報が変更されました。')
        return path
    if job['kind'] != 'url':
        raise ValueError('入力の種別が不正です。')
    if config.get('authorized_url') is not True:
        raise ValueError('許可された音声・動画の確認が必要です。')
    from yt_dlp import YoutubeDL
    root = _local_root(work_dir)
    root.mkdir(parents=True, exist_ok=True)
    folder = root / ('source-' + _source_hash(job['id']))
    # A fresh folder for every URL job prevents stale download reuse.
    max_mb = int(config.get('max_download_mb', 1024))
    if not 1 <= max_mb <= 8192:
        raise ValueError('最大ダウンロード容量は1～8192 MiBです。')
    max_bytes = max_mb * 1024 * 1024
    folder.mkdir(exist_ok=False)
    def bound_hook(status):
        if int(status.get('downloaded_bytes') or 0) > max_bytes:
            raise RuntimeError('ダウンロード容量制限を超過しました。')
    opts = {'format': 'bestaudio/best', 'outtmpl': str(folder / 'audio.%(ext)s'),
            'noplaylist': True, 'quiet': True, 'no_warnings': True, 'logger': _QuietYDLLogger(), 'socket_timeout': 30, 'retries': 2,
            'fragment_retries': 2, 'max_filesize': max_bytes, 'progress_hooks': [bound_hook],
            'overwrites': False, 'ignoreerrors': False, 'cachedir': False,
            'writethumbnail': False, 'writesubtitles': False, 'writeinfojson': False}
    url = _source_url(job['url'])
    opts["js_runtimes"] = _source_js_runtimes(url)
    try:
        with YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=True)
            if not info or info.get('entries') is not None:
                raise RuntimeError('単一動画の音声を取得できませんでした。')
        candidates = [p for p in folder.iterdir()
                      if p.is_file() and not p.is_symlink() and p.stem == 'audio'
                      and p.suffix.lower() in MEDIA_EXTENSIONS]
        if len(candidates) != 1:
            raise RuntimeError('音声の取得に失敗しました（容量制限や配信元の制限も確認してください）。')
        path = candidates[0]
        if path.stat().st_size > max_bytes or path.stat().st_size == 0:
            raise RuntimeError('空の音声、またはダウンロード容量制限超過です。')
        if config.get('preserve_downloads', config.get('preserve_download', False)):
            dest_root = _local_root(config.get('download_dir') or (_local_root(config['input_dir']).parent / 'downloaded_audio'))
            dest_root.mkdir(parents=True, exist_ok=True)
            # Exclusive create prevents overwriting a previous recording.
            dest = dest_root / (job['stem'] + path.suffix.lower())
            if dest.is_symlink() or (dest.exists() and not dest.is_file()):
                raise ValueError('ダウンロード保存先が通常ファイルではありません。')
            if not dest.exists():
                created = False
                try:
                    with path.open('rb') as src, dest.open('xb') as dst:
                        created = True
                        shutil.copyfileobj(src, dst)
                except Exception:
                    if created:
                        dest.unlink(missing_ok=True)
                    raise
            print('[download] 音声を指定フォルダに保存済み（既存ファイルは保持）。')
        return path
    except BaseException as exc:
        # This folder was created here; never remove any external input or symlink.
        if not folder.is_symlink() and folder.resolve().is_relative_to(root) and folder.is_dir():
            shutil.rmtree(folder, ignore_errors=True)
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        raise RuntimeError(f'音声の取得または保存に失敗 ({type(exc).__name__})') from None
