/* A scroll area with an overlay scrollbar that fades out, the way an editor does it.

   The native scrollbar is a permanent stripe that competes with the content beside it. On a
   dark page, especially a narrow palette, it is the brightest thing on screen. The editor
   convention is better: a thin thumb that appears while you scroll or hover, then fades.

   Scrolling stays native - wheel, keyboard, trackpad and touch are untouched. This adds the
   appearance and a draggable thumb, nothing else.

   Why an overlay rather than styling `::-webkit-scrollbar`: the pseudo-elements cannot fade
   (their opacity is not animatable), and Firefox has no equivalent, so the two browsers
   would disagree. Drawing the thumb is the only way to get one result everywhere. */

import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type CSSProperties,
  type ReactNode,
} from "react";

export interface ScrollAreaProps {
  children: ReactNode;
  /** Goes on the inner content box, so a caller's flex layout still applies to children. */
  className?: string;
  /** Classes for the scrolling element itself. */
  scrollClassName?: string;
  linger?: number;
  style?: CSSProperties;
}

export function ScrollArea({
  children,
  className,
  scrollClassName,
  linger = 900,
  style,
}: ScrollAreaProps) {
  const scroller = useRef<HTMLDivElement>(null);
  const content = useRef<HTMLDivElement>(null);
  const rail = useRef<HTMLDivElement>(null);

  const [metrics, setMetrics] = useState({ thumb: 0, top: 0, scrollable: false });
  const [visible, setVisible] = useState(false);

  /* Refs, not state: the fade timer and the drag handler both read these, and a stale
     closure here would either hide the thumb mid-drag or keep it up forever. */
  const dragging = useRef(false);
  const hovering = useRef(false);
  const timer = useRef<number | null>(null);

  const sync = useCallback(() => {
    const el = scroller.current;
    if (!el) return;
    const { scrollTop, scrollHeight, clientHeight } = el;
    if (scrollHeight <= clientHeight + 1) {
      setMetrics({ thumb: 0, top: 0, scrollable: false });
      return;
    }
    // Never thinner than a comfortable grab target, however long the content is.
    const thumb = Math.max(24, Math.round((clientHeight / scrollHeight) * clientHeight));
    const travel = clientHeight - thumb;
    const top = travel <= 0 ? 0 : Math.round((scrollTop / (scrollHeight - clientHeight)) * travel);
    setMetrics({ thumb, top, scrollable: true });
  }, []);

  const reveal = useCallback(() => {
    setVisible(true);
    if (timer.current) window.clearTimeout(timer.current);
    timer.current = window.setTimeout(() => {
      if (dragging.current || hovering.current) return;
      setVisible(false);
    }, linger);
  }, [linger]);

  /* Keep the thumb honest as the box or the content changes. Observing the inner box
     covers both: a palette that grows when a category expands changes its height. */
  useLayoutEffect(() => {
    sync();
    const el = scroller.current;
    const inner = content.current;
    if (!el || !inner) return;
    const observer = new ResizeObserver(sync);
    observer.observe(el);
    observer.observe(inner);
    return () => observer.disconnect();
  }, [sync]);

  useEffect(() => {
    return () => {
      if (timer.current) window.clearTimeout(timer.current);
    };
  }, []);

  /* Dragging the thumb. The move and up listeners sit on the window so the drag survives
     the cursor leaving an 8px-wide rail, which is the usual way a hand-rolled one breaks. */
  const onThumbDown = useCallback(
    (event: React.PointerEvent) => {
      const el = scroller.current;
      if (!el) return;
      event.preventDefault();
      event.stopPropagation();

      const startY = event.clientY;
      const startScroll = el.scrollTop;
      const range = el.scrollHeight - el.clientHeight;
      const thumb = Math.max(24, (el.clientHeight / el.scrollHeight) * el.clientHeight);
      const travel = el.clientHeight - thumb;
      if (travel <= 0 || range <= 0) return;

      dragging.current = true;
      document.body.style.userSelect = "none";

      const move = (moveEvent: PointerEvent) => {
        const delta = moveEvent.clientY - startY;
        el.scrollTop = Math.max(0, Math.min(range, startScroll + (delta / travel) * range));
      };
      const up = () => {
        dragging.current = false;
        document.body.style.userSelect = "";
        window.removeEventListener("pointermove", move);
        window.removeEventListener("pointerup", up);
        reveal();
      };
      window.addEventListener("pointermove", move);
      window.addEventListener("pointerup", up);
    },
    [reveal],
  );

  /* Clicking the rail pages toward the pointer, which is the behaviour people expect from a
     scrollbar and is cheaper than aiming at a thin thumb. */
  const onRailDown = useCallback(
    (event: React.PointerEvent) => {
      if (event.target !== rail.current) return;
      const el = scroller.current;
      const box = rail.current?.getBoundingClientRect();
      if (!el || !box) return;
      const ratio = (event.clientY - box.top) / box.height;
      el.scrollTo({ top: ratio * (el.scrollHeight - el.clientHeight), behavior: "smooth" });
      reveal();
    },
    [reveal],
  );

  return (
    <div className="scroll-area" style={style}>
      <div
        ref={scroller}
        className={scrollClassName}
        style={{
          height: "100%",
          overflowY: "auto",
          overscrollBehavior: "contain",
          // Hide the native bar; the rail below is the visible one.
          scrollbarWidth: "none",
        }}
        onScroll={() => {
          sync();
          reveal();
        }}
        onPointerEnter={() => {
          hovering.current = true;
          if (metrics.scrollable) reveal();
        }}
        onPointerLeave={() => {
          hovering.current = false;
          reveal();
        }}
      >
        <div ref={content} className={className}>
          {children}
        </div>
      </div>

      {metrics.scrollable ? (
        <div
          ref={rail}
          className="scroll-rail"
          aria-hidden
          onPointerDown={onRailDown}
          style={{
            position: "absolute",
            top: 3,
            right: 3,
            bottom: 3,
            width: 8,
            opacity: visible ? 1 : 0,
            transition: "opacity 280ms ease",
            pointerEvents: visible ? "auto" : "none",
          }}
        >
          <div
            className="scroll-thumb"
            onPointerDown={onThumbDown}
            style={{
              position: "absolute",
              right: 0,
              width: 8,
              height: metrics.thumb,
              transform: `translateY(${metrics.top}px)`,
            }}
          />
        </div>
      ) : null}
    </div>
  );
}
