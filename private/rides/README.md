# Ride Map

Every ride on one map, the travels beside it: the web side of Cycle Travels
(`dezwier/cycletravels`), at `private.learnfromdata.ai/rides/`. Open to everyone, like Accounting
and Code Analysis: visitors see an example rider's travels, signed-in users their own rides, and
can upload GPX files (or a zip of them).

Static files only, no service of its own: the site's image serves them (`website/Dockerfile` copies
this folder to `/usr/share/nginx/rides`), and its nginx (`website/nginx.conf`, private server) does
the rest at `/rides/app/`:

| Path | What |
| --- | --- |
| `/rides/` | the site page (top bar + iframe), `website/src/pages/private/[slug].astro` |
| `/rides/app/` | these files; `config.js` gets the Mapbox token when the container starts |
| `/rides/app/api/session` | the site login bridged to Cycle Travels: nginx asks `/_who` who is signed in and posts that email to the API's `POST /api/v1/site/session` with `CYCLETRAVELS_SITE_GATEWAY_KEY` (the API's `SITE_GATEWAY_KEY`); the answer is an ordinary Cycle Travels session for the rider with that email (a new rider gets a profile the phone app claims when they sign in there with that email). Signed out: 401 |
| `/rides/app/api/v1/...` | the Cycle Travels API, with the page's bearer token; `example/*` (signed out: the travels of the API's `EXAMPLE_PROFILE_ID`, with their photos) cached for 10 minutes |

The session token lives only in the page's memory: a reload asks again, so logging out of the site
ends it.

Variables on `learnfromdata-web` (`website/start.sh`): `CYCLETRAVELS_API_UPSTREAM` (default
production), `CYCLETRAVELS_SITE_GATEWAY_KEY`, `MAPBOX_TOKEN`.

Files: `index.html` (layout), `rides.js` (data and panel), `map.js` (Mapbox GL JS, styled like the
phone app's map; the camera keeps the world in the space the panel leaves free), `drawer.js` (the drawer along the bottom: a ride's stats, then
Photos and Elevation tabs with a peek of the other one, or a travel's stats and photos, and the full-screen viewer; photos come
from the API's `.../photos` with one-hour signed links), `elevation.js` (the elevation chart:
grid, axes, the line coloured by gradient, a readout and the spot on the map; the peek's
sparkline), `settings.js`
(the map's look: Monotone, Colour or Satellite, kept in the browser; roads, transit and 3D are
off in all three, the light follows the device's clock, the view opens on Europe), `rides.css`.

A change here goes live with the next deploy of `learnfromdata-web`: `/private/rides/**` is one of its Railway watch paths.
