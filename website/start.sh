#!/bin/sh
# Railway provides PORT; nginx config defaults to 80.
PORT=${PORT:-80}
# Talivo admin service (dezwier/talivo, admin-web/), reached over Railway private networking.
ADMIN_UPSTREAM=${ADMIN_UPSTREAM:-http://admin-web.railway.internal:8080}

CONF=/etc/nginx/conf.d/default.conf
sed -i "s/listen 80;/listen $PORT;/; s/listen \[::\]:80;/listen [::]:$PORT;/" "$CONF"
sed -i "s#__ADMIN_UPSTREAM__#$ADMIN_UPSTREAM#g" "$CONF"

exec nginx -g "daemon off;"
