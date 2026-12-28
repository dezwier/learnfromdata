#!/bin/sh
# Railway provides PORT; nginx config defaults to 80.
PORT=${PORT:-80}

# Private apps (../private/), also over private networking. PRIVATE_GATE_SECRET must match
# the accounting service's; without it the accounting app answers 403.
PRIVATE_AUTH_UPSTREAM=${PRIVATE_AUTH_UPSTREAM:-http://private-auth.railway.internal:8080}
ACCOUNTING_UPSTREAM=${ACCOUNTING_UPSTREAM:-http://private-accounting.railway.internal:8080}
PLATFORM_UPSTREAM=${PLATFORM_UPSTREAM:-http://private-platform.railway.internal:8080}
CODE_UPSTREAM=${CODE_UPSTREAM:-http://private-code.railway.internal:8080}
BANK_UPSTREAM=${BANK_UPSTREAM:-http://private-bank.railway.internal:8080}
# Baby (private/baby): the journal behind private.learnfromdata.ai/baby/.
BABY_UPSTREAM=${BABY_UPSTREAM:-http://private-baby.railway.internal:8080}
PRIVATE_GATE_SECRET=${PRIVATE_GATE_SECRET:-}
# Admin (private server, /admin/<app>/): the Talivo API and the credentials nginx adds on the
# way there (the browser never holds them). TALIVO_ADMIN_GATEWAY_KEY must match the API's
# ADMIN_GATEWAY_KEY; empty means the API refuses every admin request.
TALIVO_API_UPSTREAM=${TALIVO_API_UPSTREAM:-https://archipelago-production.up.railway.app}
TALIVO_API_CLIENT_KEY=${TALIVO_API_CLIENT_KEY:-}
TALIVO_ADMIN_GATEWAY_KEY=${TALIVO_ADMIN_GATEWAY_KEY:-}
# The other apps' APIs, for the shared Users and Ops pages; each *_ADMIN_GATEWAY_KEY must match
# that API's ADMIN_GATEWAY_KEY (empty: the API refuses every admin request).
MESOZOICA_ADMIN_UPSTREAM=${MESOZOICA_ADMIN_UPSTREAM:-https://mesozoica-production.up.railway.app}
MESOZOICA_ADMIN_GATEWAY_KEY=${MESOZOICA_ADMIN_GATEWAY_KEY:-}
ENCYCLOPIA_ADMIN_UPSTREAM=${ENCYCLOPIA_ADMIN_UPSTREAM:-https://api-production-b1075.up.railway.app}
ENCYCLOPIA_ADMIN_GATEWAY_KEY=${ENCYCLOPIA_ADMIN_GATEWAY_KEY:-}
CYCLETRAVELS_ADMIN_UPSTREAM=${CYCLETRAVELS_ADMIN_UPSTREAM:-https://cycletravels-production.up.railway.app}
CYCLETRAVELS_ADMIN_GATEWAY_KEY=${CYCLETRAVELS_ADMIN_GATEWAY_KEY:-}
# Ride Map (private/rides, /rides/ on the private host): the Cycle Travels API, the key that lets
# the site sign riders in there (must match the API's SITE_GATEWAY_KEY; empty: nobody can sign
# in, visitors still see the example), and a public Mapbox token restricted to the private host.
CYCLETRAVELS_API_UPSTREAM=${CYCLETRAVELS_API_UPSTREAM:-https://cycletravels-production.up.railway.app}
CYCLETRAVELS_SITE_GATEWAY_KEY=${CYCLETRAVELS_SITE_GATEWAY_KEY:-}
MAPBOX_TOKEN=${MAPBOX_TOKEN:-}
# Tree of Dinosaurs (/dino-tree/): Mesozoica's public API, read and cached by nginx.
MESOZOICA_API_UPSTREAM=${MESOZOICA_API_UPSTREAM:-https://mesozoica-production.up.railway.app}

CONF=/etc/nginx/conf.d/default.conf
sed -i "s/listen 80;/listen $PORT;/; s/listen \[::\]:80;/listen [::]:$PORT;/" "$CONF"
sed -i "s#__PRIVATE_AUTH_UPSTREAM__#$PRIVATE_AUTH_UPSTREAM#g; s#__ACCOUNTING_UPSTREAM__#$ACCOUNTING_UPSTREAM#g; s#__PLATFORM_UPSTREAM__#$PLATFORM_UPSTREAM#g; s#__CODE_UPSTREAM__#$CODE_UPSTREAM#g; s#__BANK_UPSTREAM__#$BANK_UPSTREAM#g; s#__BABY_UPSTREAM__#$BABY_UPSTREAM#g" "$CONF"
sed -i "s#__PRIVATE_GATE_SECRET__#$PRIVATE_GATE_SECRET#g" "$CONF"
sed -i "s#__TALIVO_API_UPSTREAM__#$TALIVO_API_UPSTREAM#g; s#__TALIVO_API_CLIENT_KEY__#$TALIVO_API_CLIENT_KEY#g" "$CONF"
sed -i "s#__TALIVO_ADMIN_GATEWAY_KEY__#$TALIVO_ADMIN_GATEWAY_KEY#g" "$CONF"
sed -i "s#__MESOZOICA_ADMIN_UPSTREAM__#$MESOZOICA_ADMIN_UPSTREAM#g; s#__MESOZOICA_ADMIN_GATEWAY_KEY__#$MESOZOICA_ADMIN_GATEWAY_KEY#g" "$CONF"
sed -i "s#__ENCYCLOPIA_ADMIN_UPSTREAM__#$ENCYCLOPIA_ADMIN_UPSTREAM#g; s#__ENCYCLOPIA_ADMIN_GATEWAY_KEY__#$ENCYCLOPIA_ADMIN_GATEWAY_KEY#g" "$CONF"
sed -i "s#__CYCLETRAVELS_ADMIN_UPSTREAM__#$CYCLETRAVELS_ADMIN_UPSTREAM#g; s#__CYCLETRAVELS_ADMIN_GATEWAY_KEY__#$CYCLETRAVELS_ADMIN_GATEWAY_KEY#g" "$CONF"
sed -i "s#__MESOZOICA_API_UPSTREAM__#$MESOZOICA_API_UPSTREAM#g" "$CONF"
sed -i "s#__CYCLETRAVELS_API_UPSTREAM__#$CYCLETRAVELS_API_UPSTREAM#g; s#__CYCLETRAVELS_SITE_GATEWAY_KEY__#$CYCLETRAVELS_SITE_GATEWAY_KEY#g" "$CONF"
sed -i "s#__MAPBOX_TOKEN__#$MAPBOX_TOKEN#g" /usr/share/nginx/rides/config.js

exec nginx -g "daemon off;"
