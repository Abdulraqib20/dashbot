#!/usr/bin/env node
/**
 * DashBot win-card CLI renderer.
 *
 * Reads a JSON payload (either from stdin or `--input <file>`) describing
 * the card, runs Satori to produce SVG, then resvg-js to rasterise to PNG.
 *
 * The PNG is written to stdout (or `--output <file>` if specified).
 *
 * Payload shape:
 *   {
 *     "amount": "300" | 300,         // formatted or raw integer naira value
 *     "phone": "08011111111",
 *     "headline": "You Won!",        // optional, defaults to "You Won!"
 *     "subtitle": "Sent straight to your MTN line",
 *     "ctaLabel": "Airtime Delivered",
 *     "footer": "DashBot Workers' Day giveaway"  // optional
 *   }
 *
 * Usage examples:
 *   echo '{"amount":"300","phone":"08011111111","subtitle":"Sent to MTN","ctaLabel":"Airtime Delivered"}' \
 *     | node render.mjs > card.png
 *   node render.mjs --demo > card.png
 */

import { readFileSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import satori from "satori";
import { Resvg } from "@resvg/resvg-js";

import { buildCard } from "./card.mjs";

const __dirname = dirname(fileURLToPath(import.meta.url));
const FONT_DIR = resolve(__dirname, "fonts");
const CARD_WIDTH = 480;
const CARD_HEIGHT = 760;
const OUTPUT_SCALE = 2;

const TWEMOJI_PARTY_SVG = readFileSync(
  resolve(FONT_DIR, "twemoji-1f389.svg"),
  "utf-8",
);
const TWEMOJI_PARTY_DATA_URL =
  "data:image/svg+xml;base64," +
  Buffer.from(TWEMOJI_PARTY_SVG).toString("base64");

const FONTS = [
  {
    name: "Inter",
    data: readFileSync(resolve(FONT_DIR, "Inter-Regular.ttf")),
    weight: 400,
    style: "normal",
  },
  {
    name: "Inter",
    data: readFileSync(resolve(FONT_DIR, "Inter-Bold.ttf")),
    weight: 700,
    style: "normal",
  },
  {
    name: "Inter",
    data: readFileSync(resolve(FONT_DIR, "Inter-ExtraBold.ttf")),
    weight: 800,
    style: "normal",
  },
];

async function readStdin() {
  const chunks = [];
  for await (const chunk of process.stdin) chunks.push(chunk);
  return Buffer.concat(chunks).toString("utf-8");
}

function parseArgs(argv) {
  const args = { demo: false, input: null, output: null };
  for (let i = 0; i < argv.length; i += 1) {
    const a = argv[i];
    if (a === "--demo") args.demo = true;
    else if (a === "--input") args.input = argv[++i];
    else if (a === "--output") args.output = argv[++i];
  }
  return args;
}

const DEMO_PAYLOAD = {
  amount: "300",
  phone: "08011111111",
  headline: "You Won!",
  subtitle: "Sent straight to your MTN line",
  ctaLabel: "Airtime Delivered",
  footer: "DashBot Workers' Day giveaway",
};

function normalisePayload(raw) {
  const amount =
    typeof raw.amount === "number"
      ? raw.amount.toLocaleString("en-US")
      : String(raw.amount);
  return {
    amount,
    phone: String(raw.phone || ""),
    headline: raw.headline || "You Won!",
    subtitle: raw.subtitle || "",
    ctaLabel: raw.ctaLabel || "Delivered",
    footer: raw.footer || "DashBot Workers' Day giveaway",
  };
}

async function main() {
  const args = parseArgs(process.argv.slice(2));

  let raw;
  if (args.demo) {
    raw = DEMO_PAYLOAD;
  } else if (args.input) {
    raw = JSON.parse(readFileSync(args.input, "utf-8"));
  } else {
    const stdin = await readStdin();
    if (!stdin.trim()) {
      throw new Error(
        "No input. Pass JSON via stdin, --input <file>, or use --demo.",
      );
    }
    raw = JSON.parse(stdin);
  }

  const payload = normalisePayload(raw);

  const svg = await satori(buildCard(payload), {
    width: CARD_WIDTH,
    height: CARD_HEIGHT,
    fonts: FONTS,
    loadAdditionalAsset: async (code, segment) => {
      if (code === "emoji" && segment === "🎉") {
        return TWEMOJI_PARTY_DATA_URL;
      }
      return undefined;
    },
  });

  const resvg = new Resvg(svg, {
    background: "rgba(0, 0, 0, 0)",
    fitTo: { mode: "width", value: CARD_WIDTH * OUTPUT_SCALE },
    font: { loadSystemFonts: false },
  });
  const png = resvg.render().asPng();

  if (args.output) {
    writeFileSync(args.output, png);
  } else {
    process.stdout.write(png);
  }
}

main().catch((err) => {
  console.error("[win-card] render failed:", err && err.stack ? err.stack : err);
  process.exit(1);
});
