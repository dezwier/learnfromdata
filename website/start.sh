#!/bin/sh
# Railway provides PORT; nginx config defaults to 80.
PORT=${PORT:-80}
# Talivo admin service (dezwier/talivo, admin-web/), reached over Railway private networking.
ADMIN_UPSTREAM=${ADMIN_UPSTREAM:-http://admin-web.railway.internal:8080}

# Private apps (../private/), also over private networking. PRIVATE_GATE_SECRET must match
# the accounting service's; without it the accounting app answers 403.
PRIVATE_AUTH_UPSTREAM=${PRIVATE_AUTH_UPSTREAM:-http://private-auth.railway.internal:8080}
ACCOUNTING_UPSTREAM=${ACCOUNTING_UPSTREAM:-http://private-accounting.railway.internal:8080}
PRIVATE_GATE_SECRET=${PRIVATE_GATE_SECRET:-}

CONF=/etc/nginx/conf.d/default.conf
sed -i "s/listen 80;/listen $PORT;/; s/listen \[::\]:80;/listen [::]:$PORT;/" "$CONF"
sed -i "s#__ADMIN_UPSTREAM__#$ADMIN_UPSTREAM#g" "$CONF"
sed -i "s#__PRIVATE_AUTH_UPSTREAM__#$PRIVATE_AUTH_UPSTREAM#g; s#__ACCOUNTING_UPSTREAM__#$ACCOUNTING_UPSTREAM#g" "$CONF"
sed -i "s#__PRIVATE_GATE_SECRET__#$PRIVATE_GATE_SECRET#g" "$CONF"

exec nginx -g "daemon off;"
