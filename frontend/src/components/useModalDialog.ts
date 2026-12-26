import { useEffect, useRef, type RefObject } from 'react';

/**
 * Shared accessible modal lifecycle:
 * - Saves previous focus and moves focus to `initialFocusRef` only on open transition.
 * - Uses a ref for `onClose` so parent re-renders do NOT thrash focus.
 * - Closes on Escape and restores focus when closed.
 */
export function useModalDialog(
  open: boolean,
  onClose: () => void,
  initialFocusRef: RefObject<HTMLElement | null>,
): void {
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;

  useEffect(() => {
    if (!open) return;
    const previousFocus = document.activeElement as HTMLElement | null;
    initialFocusRef.current?.focus();

    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        onCloseRef.current();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      previousFocus?.focus();
    };
  }, [open, initialFocusRef]);
}
