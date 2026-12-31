/** A production build's origin is supplied externally, never inferred from a preview URL.
 * @param {string | undefined} input @returns {string | undefined} */
export function siteOrigin(input) {
  if (input === undefined) return undefined;
  const url = new URL(input);
  if (url.protocol !== "https:" || url.username || url.password || url.pathname !== "/" || url.search || url.hash) {
    throw new Error("TABGRAD_SITE_URL must be an HTTPS origin without credentials, path, query or fragment");
  }
  return url.origin + "/";
}

/** @param {string | undefined} origin @param {string} image @param {string} alt */
export function socialHead(origin, image = "/social/tabgrad.png", alt = "Tabgrad. PyTorch code in your browser. Nothing to install.") {
  if (!origin) return [];
  const url = new URL(image, origin).href;
  return [
    { tag: "meta", attrs: { property: "og:image", content: url } },
    { tag: "meta", attrs: { property: "og:image:alt", content: alt } },
    { tag: "meta", attrs: { property: "og:image:width", content: "1200" } },
    { tag: "meta", attrs: { property: "og:image:height", content: "630" } },
    { tag: "meta", attrs: { property: "og:image:type", content: "image/png" } },
    { tag: "meta", attrs: { name: "twitter:image", content: url } },
    { tag: "meta", attrs: { name: "twitter:image:alt", content: alt } },
  ];
}

/** Public discovery uses the same explicit origin as canonical URLs.
 * @param {string | undefined} origin @returns {string} */
export function robotsTxt(origin) {
  return "User-agent: *\nAllow: /\n" + (origin ? `Sitemap: ${new URL("sitemap-index.xml", origin).href}\n` : "");
}

/** One article's structured data, from its native validated metadata.
 * Calendar dates retain their actual precision; no publication time is invented.
 * @param {string | undefined} origin @param {string} id
 * @param {{title:string,description:string,author:string,date:string}} post
 * @returns {string | undefined} */
export function articleStructuredData(origin, id, post) {
  if (!origin) return undefined;
  const url = new URL(`blog/${id}/`, origin).href;
  return JSON.stringify({
    "@context": "https://schema.org", "@type": "BlogPosting",
    "@id": url + "#article", url, mainEntityOfPage: url,
    headline: post.title, description: post.description,
    author: { "@type": "Person", name: post.author }, datePublished: post.date,
    image: new URL(`social/article-${id}.png`, origin).href,
  }).replaceAll("<", "\\u003c");
}

/** Shared across versions, with no release-specific claims on the card. */
export const sectionCards = new Map([
  { id: "playground", label: "Playground", title: "Trace a gradient.", description: "Edit the code and explore the result.", illustration: "functional-gradients" },
  { id: "start", label: "Get started", title: "Add Tabgrad to your site.", description: "Two complete HTML examples.", illustration: "website-integration" },
  { id: "docs", label: "Documentation", title: "How Tabgrad works.", description: "Concepts, operations and architecture.", illustration: "learning" },
  { id: "versions", label: "Versions", title: "What can I run?", description: "Check support by release and device.", illustration: "backends" },
  { id: "changelog", label: "Changelog", title: "What’s new in Tabgrad?", description: "Release notes and runnable examples.", illustration: "matrix-products" },
  { id: "about", label: "About", title: "Inside Tabgrad.", description: "An open source project for browser computation.", illustration: "open-source" },
  { id: "contact", label: "Contact", title: "Get in touch.", description: "Work with Isaac or share an idea for Tabgrad.", illustration: "conversation" },
  { id: "blog", label: "Blog", title: "Building Tabgrad.", description: "Notes from the project.", illustration: "language-files" },
  { id: "licenses", label: "Licenses", title: "Project licenses.", description: "Tabgrad and its dependencies.", illustration: "project-files" },
].map(card => [`/${card.id}/`, card]));
