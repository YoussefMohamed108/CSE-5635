# Running the backend on my PC

The website on Vercel (https://cv237239.vercel.app/) holds no OpenCV code. Its `/api/cv/*` route forwards
each request, with the secret `X-CV-Key` header, to `CV_BACKEND_URL`. That URL points at the FastAPI app
in `backend/` running on my Windows PC. A **Cloudflare named tunnel** gives the PC a fixed public address,
**https://api.pc-ex.store**, with no open ports on the router.

```
Browser ─► Vercel (web/) ─► https://api.pc-ex.store ─► Cloudflare ─► cloudflared on the PC ─► 127.0.0.1:8000 (FastAPI)
```

When the PC is off, the site still works: every page shows the saved outputs in `web/public/samples/<slug>/`.

## 1. Python environment (once)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt          # includes onnxruntime for the Tier 3 models
copy .env.example .env                   # then set CV_API_KEY to a long random string
```

## 2. Move pc-ex.store's DNS to Cloudflare (once)

A named tunnel needs the domain's DNS on Cloudflare (the free plan is enough). The domain stays registered
at GoDaddy; only the nameservers change.

1. **Note the records the other site uses.** In Vercel, open the project that uses pc-ex.store, then
   Settings, Domains. Write down what Vercel asks for, usually an `A` record for `@` and a `CNAME` for `www`.
   If the domain uses Vercel's nameservers (`ns1.vercel-dns.com`), also copy any extra records from
   Vercel's Domains page (Team, Domains, pc-ex.store), such as mail records.
2. **Add the site to Cloudflare.** In dash.cloudflare.com choose Add a domain, enter `pc-ex.store`, pick the
   **Free** plan, and let it scan the existing records.
3. **Check the DNS records** Cloudflare imported against step 1. Add anything missing. Set the records that
   point at Vercel to **DNS only** (grey cloud), as Vercel recommends, so Vercel keeps issuing the certificate.
4. **Change the nameservers at GoDaddy.** In GoDaddy, My Products, pc-ex.store, DNS, Nameservers, choose
   "I'll use my own nameservers" and paste the two Cloudflare nameservers. If DNSSEC is on at GoDaddy, turn
   it off first.
5. Wait until Cloudflare marks the domain **Active** (often minutes, up to 24 hours). Check that the other
   site still opens.

## 3. Create the tunnel (once)

```powershell
winget install --id Cloudflare.cloudflared
cloudflared tunnel login                                   # browser opens: pick pc-ex.store
cloudflared tunnel create cv-backend                       # prints the tunnel id, writes <id>.json
cloudflared tunnel route dns cv-backend api.pc-ex.store    # adds the api CNAME in Cloudflare
```

Copy [`backend/cloudflared-config.example.yml`](../backend/cloudflared-config.example.yml) to
`%USERPROFILE%\.cloudflared\config.yml` and fill in the tunnel id and your Windows user name.

## 4. Point the website at it (once)

In Vercel, project **web**, Settings, Environment Variables (Production):

| Name | Value |
|------|-------|
| `CV_BACKEND_URL` | `https://api.pc-ex.store` |
| `CV_API_KEY` | the same value as in `.env` |

Then Deployments, latest, Redeploy, so the new values take effect.

## 5. Every time

```powershell
.\backend\run_windows.ps1
```

This starts the tunnel and the backend; Ctrl+C stops both. Checks:

- `https://api.pc-ex.store/health` returns `{"ok": true, "projects": [...]}`, so the tunnel reaches the PC.
- Any `https://api.pc-ex.store/api/...` call without the key returns 401, so only the website can use it.
- The badge at the top of https://cv237239.vercel.app/ turns green ("Backend online").

Optional: `cloudflared service install` runs the tunnel as a Windows service, so only uvicorn needs starting.

## Fallback: ngrok

If Cloudflare is not active yet, ngrok works with no domain:

```powershell
ngrok config add-authtoken <token>          # free account; note your fixed dev domain
.\backend\run_windows.ps1 -Ngrok your-name.ngrok-free.app
```

Then set `CV_BACKEND_URL=https://your-name.ngrok-free.app` in Vercel and redeploy. The web proxy already
sends the header that skips ngrok's browser warning page.

## Why Cloudflare over ngrok

| | Cloudflare named tunnel | ngrok free |
|---|---|---|
| Address | My own domain, `api.pc-ex.store` | `*.ngrok-free.app` dev domain |
| Limits | No bandwidth or request cap on the free plan | Monthly bandwidth and request caps |
| Interstitial page | None | Warning page (skipped by our header) |
| Setup | Domain on Cloudflare DNS, one-time login | One auth token |
