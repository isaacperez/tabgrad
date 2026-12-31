import { defineRouteMiddleware } from "@astrojs/starlight/route-data";
import data from "../.generated/site-data.json";
import { documentationPage, documentationSidebar } from "../scripts/documentation-navigation.mjs";
import { sectionCards } from "../scripts/publication.mjs";
import documentationStyles from "./styles/documentation.css?url&no-inline";
import compatibilityStyles from "./styles/operation-compatibility.css?url&no-inline";

export const onRequest = defineRouteMiddleware(async (context, next) => {
  const document = documentationPage(data, context.url.pathname);
  const route = context.locals.starlightRoute;
  const card = sectionCards.get(document ? "/docs/" : context.url.pathname.startsWith("/changelog/") ? "/changelog/" : context.url.pathname);
  if (card && context.site) {
    const url = new URL(`social/${card.id}.png`, context.site).href;
    for (const entry of route.head) {
      if (entry.tag !== "meta" || !entry.attrs) continue;
      const key = entry.attrs.property ?? entry.attrs.name;
      if (key === "og:image" || key === "twitter:image") entry.attrs.content = url;
      if (key === "og:image:alt" || key === "twitter:image:alt") entry.attrs.content = `Tabgrad · ${card.label}. ${card.title} ${card.description}`;
    }
  }
  route.head.push({ tag: "meta", attrs: { name: "tabgrad-documentation-version", content: document?.version ?? "site" } });
  if (document) route.head.push({ tag: "meta", attrs: { name: "tabgrad-search-version", content: document.version, "data-pagefind-filter": "scope[content]" } });
  if (!document || document.version === data.runtimeVersion) route.head.push({ tag: "meta", attrs: { name: "tabgrad-search-current", content: "current", "data-pagefind-filter": "scope[content]" } });
  if (document) {
    route.head.push({ tag: "link", attrs: { rel: "stylesheet", href: documentationStyles } });
    if (document.operationCompatibility) route.head.push({ tag: "link", attrs: { rel: "stylesheet", href: compatibilityStyles } });
    route.hasSidebar = true;
    route.sidebar = documentationSidebar(data, context.url.pathname);
    route.pagination = { prev: undefined, next: undefined };
    const title = route.head.find(entry => entry.tag === "title");
    if (title) title.content = `v${document.version} · ${title.content}`;
    const socialTitle = route.head.find(entry => entry.tag === "meta" && entry.attrs?.property === "og:title");
    if (socialTitle?.attrs) socialTitle.attrs.content = `${socialTitle.attrs.content} · Tabgrad ${document.version}`;
    if (document.alias) {
      const canonical = new URL(document.canonicalRoute, context.site ?? context.url).href;
      route.head = route.head.map(entry => entry.tag === "link" && entry.attrs?.rel === "canonical"
        ? { ...entry, attrs: { ...entry.attrs, href: canonical } }
        : entry.tag === "meta" && entry.attrs?.property === "og:url"
          ? { ...entry, attrs: { ...entry.attrs, content: canonical } } : entry);
    }
  }
  await next();
});
