
import React, { useEffect, useState } from "react";

export default function Toast({ type = "success", text = "", ttl = 2500 }) {
  const [show, setShow] = useState(Boolean(text));
  useEffect(() => {
    if (!text) return;
    setShow(true);
    const t = setTimeout(() => setShow(false), ttl);
    return () => clearTimeout(t);
  }, [text, ttl]);

  if (!show) return null;
  return <div className={`toast ${type}`}>{text}</div>;
}
