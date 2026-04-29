/**
 * Win-card React/JSX-style component for Satori.
 *
 * We use plain `h(type, props, ...children)` (Satori reads React-shaped
 * trees, no JSX transpiler needed). The styling follows the airbot.online
 * "You Won!" modal: white rounded card on transparent background, big
 * party emoji, headline + subtitle, hero amount in green, phone number
 * pill, and a green CTA-style "Delivered" button with checkmark.
 */

const COLORS = {
  text: "#111827",
  muted: "#6b7280",
  green: "#16a34a",
  greenShadow: "rgba(22, 163, 74, 0.32)",
  border: "#d1d5db",
  footer: "#9ca3af",
  card: "#ffffff",
  cardShadow: "rgba(15, 23, 42, 0.16)",
  cardShadowSoft: "rgba(15, 23, 42, 0.08)",
  cardOuter: "#f3f4f6",
  checkBg: "rgba(255, 255, 255, 0.22)",
};

function h(type, props, ...children) {
  const flat = children.flat().filter((c) => c !== undefined && c !== null && c !== false);
  return {
    type,
    props: {
      ...(props || {}),
      children: flat.length === 1 ? flat[0] : flat,
    },
  };
}

function checkmark() {
  return h("div", {
    style: {
      width: 22,
      height: 22,
      borderRadius: 11,
      backgroundColor: COLORS.checkBg,
      display: "flex",
      alignItems: "center",
      justifyContent: "center",
      marginRight: 10,
      color: "#ffffff",
      fontSize: 14,
      fontWeight: 800,
    },
  }, "✓");
}

export function buildCard({
  amount,
  phone,
  headline = "You Won!",
  subtitle,
  ctaLabel,
  footer = "DashBot Workers' Day giveaway",
}) {
  return h(
    "div",
    {
      style: {
        width: "100%",
        height: "100%",
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        backgroundColor: COLORS.cardOuter,
        padding: 28,
        fontFamily: "Inter",
      },
    },
    h(
      "div",
      {
        style: {
          width: 384,
          display: "flex",
          flexDirection: "column",
          alignItems: "center",
          padding: "40px 34px 30px 34px",
          backgroundColor: COLORS.card,
          borderRadius: 28,
          boxShadow: `0 30px 60px ${COLORS.cardShadow}, 0 12px 24px ${COLORS.cardShadowSoft}`,
        },
      },
      h(
        "div",
        {
          style: {
            display: "flex",
            width: 72,
            height: 72,
            alignItems: "center",
            justifyContent: "center",
            marginBottom: 14,
            fontSize: 60,
            lineHeight: 1,
          },
        },
        "🎉",
      ),
      h(
        "div",
        {
          style: {
            fontSize: 32,
            fontWeight: 800,
            color: COLORS.text,
            letterSpacing: "-0.025em",
            marginBottom: 6,
            lineHeight: 1.1,
          },
        },
        headline,
      ),
      h(
        "div",
        {
          style: {
            fontSize: 15,
            color: COLORS.muted,
            marginBottom: 22,
            fontWeight: 500,
            lineHeight: 1.4,
            textAlign: "center",
          },
        },
        subtitle,
      ),
      h(
        "div",
        {
          style: {
            fontSize: 64,
            fontWeight: 800,
            color: COLORS.green,
            letterSpacing: "-0.04em",
            lineHeight: 1,
            marginBottom: 24,
            display: "flex",
          },
        },
        `\u20a6${amount}`,
      ),
      h(
        "div",
        {
          style: {
            width: 316,
            height: 56,
            border: `1.5px solid ${COLORS.border}`,
            borderRadius: 14,
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            fontSize: 18,
            fontWeight: 700,
            color: COLORS.text,
            marginBottom: 22,
            letterSpacing: "0.02em",
            backgroundColor: COLORS.card,
          },
        },
        phone,
      ),
      h(
        "div",
        {
          style: {
            width: 316,
            height: 58,
            backgroundColor: COLORS.green,
            borderRadius: 16,
            color: "#ffffff",
            fontSize: 17,
            fontWeight: 700,
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            marginBottom: 18,
            letterSpacing: "0.005em",
            boxShadow: `0 8px 18px ${COLORS.greenShadow}`,
          },
        },
        checkmark(),
        ctaLabel,
      ),
      h(
        "div",
        {
          style: {
            fontSize: 12.5,
            color: COLORS.footer,
            fontWeight: 500,
            letterSpacing: "0.02em",
          },
        },
        footer,
      ),
    ),
  );
}
