"""Paced anonymous read-only access to the Hub. Never requests a weight file's body."""
import json, threading, time, urllib.error, urllib.parse, urllib.request
class Pace:
    def __init__(s, rate): s.dt, s.t, s.l = 1 / rate, 0, threading.Lock()
    def wait(s):
        with s.l: n = max(time.time(), s.t); s.t = n + s.dt
        time.sleep(max(0, n - time.time()))
    def back(s, sec):
        with s.l: s.t = max(s.t, time.time() + sec)
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(s, *a): return None
RAW = urllib.request.build_opener(NoRedirect); FOL = urllib.request.build_opener()
UA = {"User-Agent": "python-research-script"}
def call(url, pace, head=False, cap=3_000_000):
    """-> (status, headers, body). HEAD does not follow redirects, so no storage host is contacted."""
    for k in range(6):
        pace.wait()
        try:
            r = (RAW if head else FOL).open(urllib.request.Request(url, headers=UA, method="HEAD" if head else "GET"), timeout=40)
            return r.status, dict((a.lower(), b) for a, b in r.headers.items()), b"" if head else r.read(cap)
        except urllib.error.HTTPError as e:
            h = dict((a.lower(), b) for a, b in e.headers.items())
            if e.code == 429 or e.code >= 500: pace.back(60 if e.code == 429 else 5); continue
            return e.code, h, b""
        except Exception: time.sleep(3 * (k + 1))
    return 0, {}, b""
def url(repo, f, kind="", rev="main"): return f"https://huggingface.co/{kind}{repo}/resolve/{rev}/{urllib.parse.quote(f)}"
