"""Run Python inside the stage's Kit (debug port, 127.0.0.1 only): python3 dev/run.py 'print(ext.status())'
or python3 dev/run.py -f script.py. `ext` is the extension object."""
import json
import sys
import urllib.request

src = open(sys.argv[2]).read() if sys.argv[1] == "-f" else sys.argv[1]
r = json.loads(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8641", src.encode()), timeout=70).read())
print(r.get("out", ""), end="")
if r.get("error"):
    print(r["error"], file=sys.stderr)
    sys.exit(1)
