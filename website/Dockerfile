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
RUN npm run build && test -f dist/artifacts/budget/index.html && test -f dist/artifacts/dino-tree/index.html && test -f dist/artifacts/dog-breeds/embed/model/finetuned.onnx && test -f dist/artifacts/dog-breeds/embed/train/predict.py && test -f dist/artifacts/pregnancy/embed/journal.js

# The admin UI (private/admin): served by this nginx on the private host only, after the login.
FROM --platform=linux/amd64 node:22-alpine AS admin

WORKDIR /app/private/admin
COPY private/admin/package.json private/admin/package-lock.json ./
RUN npm ci
COPY private/admin/ ./
RUN npm run build && test -f dist/index.html && test -f dist-hub/hub.html

FROM --platform=linux/amd64 nginx:alpine

COPY --from=build /app/website/dist /usr/share/nginx/html
# Outside the public root, so learnfromdata.ai itself can never serve it.
COPY --from=admin /app/private/admin/dist /usr/share/nginx/admin
# The hub (private/admin src/hub): the public part, its own build, served on learnfromdata.ai at /hub/.
COPY --from=admin /app/private/admin/dist-hub /usr/share/nginx/hub
# Ride Map (private/rides): static files, served on the private host at /rides/app/.
COPY private/rides/ /usr/share/nginx/rides/
# Baby: the pregnancy artifact once more, served on the private host at /baby/app/ next to its
# journal (private/baby), so a signed-in family can keep photos, notes and values on it.
COPY --from=build /app/website/dist/artifacts/pregnancy/embed /usr/share/nginx/baby
COPY website/nginx.conf /etc/nginx/conf.d/default.conf
COPY website/start.sh /start.sh

# image_filter (shipped with nginx:alpine) scales down Mesozoica's art for /dino-tree/img/.
RUN sed -i '1i load_module modules/ngx_http_image_filter_module.so;' /etc/nginx/nginx.conf \
    && test -f /etc/nginx/modules/ngx_http_image_filter_module.so \
    && chmod +x /start.sh

EXPOSE 80
CMD ["/start.sh"]
