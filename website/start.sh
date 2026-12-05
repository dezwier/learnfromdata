#!/bin/sh
# Railway provides PORT; nginx config defaults to 80.
PORT=${PORT:-80}
# Talivo admin UI (dezwier/talivo, admin-web/), reached over Railway private networking (private server, /admin/talivo/app/).
ADMIN_UPSTREAM=${ADMIN_UPSTREAM:-http://admin-web.railway.internal:8080}

# Private apps (../private/), also over private networking. PRIVATE_GATE_SECRET must match
# the accounting service's; without it the accounting app answers 403.
PRIVATE_AUTH_UPSTREAM=${PRIVATE_AUTH_UPSTREAM:-http://private-auth.railway.internal:8080}
ACCOUNTING_UPSTREAM=${ACCOUNTING_UPSTREAM:-http://private-accounting.railway.internal:8080}
PLATFORM_UPSTREAM=${PLATFORM_UPSTREAM:-http://private-platform.railway.internal:8080}
CODE_UPSTREAM=${CODE_UPSTREAM:-http://private-code.railway.internal:8080}
PRIVATE_GATE_SECRET=${PRIVATE_GATE_SECRET:-}
# Admin (private server, /admin/<app>/): the Talivo API and the credentials nginx adds on the
# way there (the browser never holds them). TALIVO_ADMIN_GATEWAY_KEY must match the API's
# ADMIN_GATEWAY_KEY; empty means the API refuses every admin request.
TALIVO_API_UPSTREAM=${TALIVO_API_UPSTREAM:-https://archipelago-production.up.railway.app}
TALIVO_API_CLIENT_KEY=${TALIVO_API_CLIENT_KEY:-}
TALIVO_ADMIN_GATEWAY_KEY=${TALIVO_ADMIN_GATEWAY_KEY:-}
# Tree of Dinosaurs (/dino-tree/): Mesozoica's public API, read and cached by nginx.
MESOZOICA_API_UPSTREAM=${MESOZOICA_API_UPSTREAM:-https://mesozoica-production.up.railway.app}

CONF=/etc/nginx/conf.d/default.conf
sed -i "s/listen 80;/listen $PORT;/; s/listen \[::\]:80;/listen [::]:$PORT;/" "$CONF"
sed -i "s#__ADMIN_UPSTREAM__#$ADMIN_UPSTREAM#g" "$CONF"
sed -i "s#__PRIVATE_AUTH_UPSTREAM__#$PRIVATE_AUTH_UPSTREAM#g; s#__ACCOUNTING_UPSTREAM__#$ACCOUNTING_UPSTREAM#g; s#__PLATFORM_UPSTREAM__#$PLATFORM_UPSTREAM#g; s#__CODE_UPSTREAM__#$CODE_UPSTREAM#g" "$CONF"
sed -i "s#__PRIVATE_GATE_SECRET__#$PRIVATE_GATE_SECRET#g" "$CONF"
sed -i "s#__TALIVO_API_UPSTREAM__#$TALIVO_API_UPSTREAM#g; s#__TALIVO_API_CLIENT_KEY__#$TALIVO_API_CLIENT_KEY#g" "$CONF"
sed -i "s#__TALIVO_ADMIN_GATEWAY_KEY__#$TALIVO_ADMIN_GATEWAY_KEY#g" "$CONF"
sed -i "s#__MESOZOICA_API_UPSTREAM__#$MESOZOICA_API_UPSTREAM#g" "$CONF"

exec nginx -g "daemon off;"
