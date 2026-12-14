# Website (Next.js on Vercel)

The portfolio site: a home grid of all ten projects, a **project switcher** in the header (plus a sidebar
on wide screens), and one page per project at `/p/<slug>` where visitors upload an image and run it.

- Project list: [`lib/projects.ts`](lib/projects.ts) (keep in sync with `../docs/projects.json`).
- Backend proxy: [`app/api/cv/[...path]/route.ts`](app/api/cv/[...path]/route.ts) forwards
  `POST /api/cv/<slug>/process` to `CV_BACKEND_URL` with the secret `CV_API_KEY` header.
- When the backend is offline the page shows saved example outputs from `public/samples/<slug>/`.

## Local development
```bash
cp .env.example .env.local   # point CV_BACKEND_URL at http://127.0.0.1:8000
npm install
npm run dev
```

## Deploy on Vercel
Live at **https://cv237239.vercel.app/**. Import the GitHub repo in Vercel, set **Root Directory = `web`**, and add the env vars
`CV_BACKEND_URL` (`https://api.pc-ex.store`, the Cloudflare tunnel to the PC; see [docs/BACKEND.md](../docs/BACKEND.md)) and `CV_API_KEY`. Every push to `main` redeploys.
