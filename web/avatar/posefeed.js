// The live pose of one camera from the pose server: a WebSocket (/ws/<cam>), or Server-Sent Events (/events/<cam>)
// if WebSockets do not get through.
//
// Why a WebSocket: browsers keep at most 6 HTTP connections open to one address, and every MJPEG picture or event
// stream holds one for good. With a few pages open (cameras, avatar, game) new pages to :8522 could not even load.
// WebSockets do not count against that limit, and the MJPEG pictures go to the video port (videoBase), so :8522
// stays free for loading pages and files.
//
//   const feed = openPoseFeed(base, cam, (json) => { ... });   feed.kind = "ws" | "sse", feed.close()
//   videoBase(base) -> the pose server's video port (the page's port + 1: 8522 -> 8523), or ?video=<url>

export function videoBase(base, params = new URLSearchParams(location.search)) {
  if (params.get("video")) return params.get("video");
  const u = new URL(base);
  u.port = String((+u.port || 80) + 1);
  return u.origin;
}

export function openPoseFeed(base, cam, onMessage) {
  const wsUrl = `${base.replace(/^http/, "ws")}/ws/${cam}`;
  const feed = { kind: null, messages: 0, close: null };
  let ws = null, es = null, closed = false, fails = 0;
  const useSSE = () => {
    feed.kind = "sse";
    es = new EventSource(`${base}/events/${cam}`);
    es.onmessage = (ev) => { feed.messages += 1; onMessage(ev.data); };
  };
  const connect = () => {
    if (closed) return;
    let opened = false;
    try {
      ws = new WebSocket(wsUrl);
    } catch {
      useSSE();
      return;
    }
    ws.onopen = () => { opened = true; fails = 0; feed.kind = "ws"; };
    ws.onmessage = (ev) => { feed.messages += 1; onMessage(ev.data); };
    ws.onclose = () => {
      if (closed) return;
      if (!opened) fails += 1;
      if (fails >= 3) useSSE();                       // WebSockets blocked (proxy, old server): events instead
      else setTimeout(connect, opened ? 500 : 1500);
    };
  };
  feed.close = () => { closed = true; if (ws) ws.close(); if (es) es.close(); };
  connect();
  return feed;
}
