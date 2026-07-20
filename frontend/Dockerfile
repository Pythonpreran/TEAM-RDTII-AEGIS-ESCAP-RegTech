# syntax=docker/dockerfile:1
#
# RDTII-AEGIS Audit UI image (aegis-frontend).
#
# Multi-stage build: compile the React/Vite app, then serve the static bundle
# with nginx. nginx also reverse-proxies /api to the aegis-app backend so the
# browser only needs to reach a single origin (:3000).

# ---- Stage 1: build the static bundle ----
FROM node:20-alpine AS build

WORKDIR /app

# Install dependencies against the lockfile-less manifest. `npm install` is used
# (rather than `npm ci`) because the scaffold ships without a package-lock.json.
COPY package.json ./
RUN npm install

# Build the production bundle (tsc -b && vite build -> /app/dist).
COPY . .
RUN npm run build

# ---- Stage 2: serve with nginx ----
FROM nginx:1.27-alpine AS runtime

# SPA + reverse-proxy config.
COPY nginx.conf /etc/nginx/conf.d/default.conf

# Static assets produced by the build stage.
COPY --from=build /app/dist /usr/share/nginx/html

EXPOSE 3000

# nginx runs in the foreground so the container stays alive.
CMD ["nginx", "-g", "daemon off;"]
