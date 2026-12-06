# Build context is the REPO ROOT (Railway root directory "/", Dockerfile path
# website/Dockerfile), so the site can bundle the standalone pages in artifacts/.
# Railway runs linux/amd64; explicit platform avoids multi-arch issues.
FROM --platform=linux/amd64 node:20-alpine AS build

WORKDIR /app/website

# Contact forms post to the Talivo API; baked in at build time.
ARG PUBLIC_API_BASE_URL=https://archipelago-production.up.railway.app
ENV PUBLIC_API_BASE_URL=${PUBLIC_API_BASE_URL}

COPY website/package.json website/package-lock.json ./
RUN npm ci

COPY artifacts/ /app/artifacts/
COPY website/ ./
# prebuild copies ../artifacts/<slug>/ into public/artifacts/<slug>/
RUN npm run build && test -f dist/artifacts/budget/index.html && test -f dist/artifacts/dino-tree/index.html

FROM --platform=linux/amd64 nginx:alpine

COPY --from=build /app/website/dist /usr/share/nginx/html
COPY website/nginx.conf /etc/nginx/conf.d/default.conf
COPY website/start.sh /start.sh

# image_filter (shipped with nginx:alpine) scales down Mesozoica's art for /dino-tree/img/.
RUN sed -i '1i load_module modules/ngx_http_image_filter_module.so;' /etc/nginx/nginx.conf \
    && test -f /etc/nginx/modules/ngx_http_image_filter_module.so \
    && chmod +x /start.sh

EXPOSE 80
CMD ["/start.sh"]
