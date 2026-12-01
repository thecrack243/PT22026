"""One-off: screenshot the Model insights card via headless CDP."""
import base64, json, subprocess, time
import urllib.request
import websocket

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
proc = subprocess.Popen([CHROME, "--headless=new", "--remote-debugging-port=9222",
                         "--window-size=1600,1200", "--hide-scrollbars",
                         r"--user-data-dir=C:\Users\www\PT22026\ngo090\.workbuddy\chrome-prof",
                         "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(3)

info = json.load(urllib.request.urlopen("http://127.0.0.1:9222/json"))
page = next(t for t in info if t["type"] == "page")
ws = websocket.create_connection(page["webSocketDebuggerUrl"], timeout=30)
mid = 0

def send(method, **params):
    global mid
    mid += 1
    ws.send(json.dumps({"id": mid, "method": method, "params": params}))
    while True:
        msg = json.loads(ws.recv())
        if msg.get("id") == mid:
            return msg.get("result", {})

def js(expr):
    r = send("Runtime.evaluate", expression=expr, returnByValue=True)
    return r.get("result", {}).get("value")

send("Page.enable")
send("Page.navigate", url="http://localhost:8501")
time.sleep(14)

expr_click = """
(() => {
  const els = [...window.parent.document.querySelectorAll('button')];
  const b = els.find(e => e.innerText.includes('Model insights'));
  if (!b) return 'no-button';
  const r = b.getBoundingClientRect();
  const x = r.x + r.width/2, y = r.y + r.height/2;
  const opts = {bubbles:true, cancelable:true, view:window, clientX:x, clientY:y};
  for (const t of ['pointerdown','mousedown','pointerup','mouseup','click'])
    b.dispatchEvent(new MouseEvent(t, opts));
  return 'clicked';
})()
"""
print("nav:", js(expr_click))
time.sleep(12)

scroll = """
(() => {
  const d = window.parent.document;
  const marks = [...d.querySelectorAll('.fa-ctitle span')];
  const t = marks.find(e => e.innerText.includes('Where the fraud hides'));
  if (!t) return 'no-card';
  t.scrollIntoView({block:'start'});
  window.parent.scrollTo(0, window.parent.scrollY - 60);
  return 'scrolled';
})()
"""
print("scroll:", js(scroll))
time.sleep(2)
shot = send("Page.captureScreenshot", format="png")
open(r"C:\Users\www\PT22026\ngo090\.workbuddy\shots\model_insights_bands.png", "wb").write(base64.b64decode(shot["data"]))
ws.close()
proc.terminate()
print("saved")
