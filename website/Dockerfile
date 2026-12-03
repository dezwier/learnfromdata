# Railway runs linux/amd64; explicit platform avoids multi-arch issues
FROM --platform=linux/amd64 node:20-alpine AS build

WORKDIR /app

# Contact forms post to the Talivo API; baked in at build time.
ARG PUBLIC_API_BASE_URL=https://archipelago-production.up.railway.app
ENV PUBLIC_API_BASE_URL=${PUBLIC_API_BASE_URL}

COPY package.json package-lock.json ./
RUN npm ci

COPY . .
RUN npm run build

FROM --platform=linux/amd64 nginx:alpine

COPY --from=build /app/dist /usr/share/nginx/html
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY start.sh /start.sh

RUN chmod +x /start.sh

EXPOSE 80
CMD ["/start.sh"]
