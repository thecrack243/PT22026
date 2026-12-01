"""Screenshot the deployed app: first paint, and the text it renders."""
import base64, json, subprocess, sys, time, urllib.request
import websocket

URL = sys.argv[1] if len(sys.argv) > 1 else "https://fraudintelai.streamlit.app/"
OUT = r"C:\Users\www\PT22026\ngo090\.workbuddy\shots\deployed.png"
PORT = 9231

proc = subprocess.Popen([r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                         "--headless=new", f"--remote-debugging-port={PORT}",
                         "--window-size=1500,1100", "--hide-scrollbars",
                         r"--user-data-dir=C:\Users\www\PT22026\ngo090\.workbuddy\chrome-deployed",
                         "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(4)
info = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json"))
page = next(t for t in info if t["type"] == "page")
ws = websocket.create_connection(page["webSocketDebuggerUrl"], timeout=60)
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
    return send("Runtime.evaluate", expression=expr, returnByValue=True).get("result", {}).get("value")

send("Page.enable")
send("Emulation.setDeviceMetricsOverride", width=1500, height=1100, deviceScaleFactor=1, mobile=False)
send("Page.navigate", url=URL)
time.sleep(30)          # a cold Community Cloud app can take ~20s to wake

info = js("""(() => {
  const b = getComputedStyle(document.body).backgroundColor;
  const first = document.querySelector('[data-testid="stAppViewContainer"]');
  const bg = first ? getComputedStyle(first).backgroundColor : null;
  const txt = document.body.innerText.replace(/\\s+/g, ' ').slice(0, 500);
  const alerts = [...document.querySelectorAll('[data-testid="stAlert"], [data-testid="stException"]')]
      .map(e => e.innerText.replace(/\\s+/g, ' ').slice(0, 160));
  return JSON.stringify({bodyBg: b, appBg: bg, text: txt, alerts});
})()""")
print(info)

shot = send("Page.captureScreenshot", format="png", captureBeyondViewport=True)
open(OUT, "wb").write(base64.b64decode(shot["data"]))
print("saved", OUT)
ws.close()
proc.terminate()
