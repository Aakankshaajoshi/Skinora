import { useEffect, useRef, useState } from "react";
import { SwitchCamera } from "lucide-react";
import { Dialog } from "./bits";

const ERRORS = {
  NotAllowedError: "Camera access is blocked. Allow it in your browser settings, or upload a photo.",
  NotFoundError: "No camera was found. Upload a photo instead.",
  NotReadableError: "Another app is using the camera. Close it and try again.",
};

export default function Camera({ onCapture, onCancel }) {
  const video = useRef(null);
  const [facing, setFacing] = useState("user");
  const [several, setSeveral] = useState(false);
  const [ready, setReady] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    let stream, stopped = false;
    setReady(false);
    if (!navigator.mediaDevices?.getUserMedia) { setError("This browser cannot use the camera here. Upload a photo instead."); return; }
    navigator.mediaDevices.getUserMedia({ audio: false, video: { facingMode: { ideal: facing }, width: { ideal: 1920 }, height: { ideal: 1080 } } })
      .then(async (s) => {
        stream = s;
        if (stopped) return s.getTracks().forEach((t) => t.stop());
        video.current.srcObject = s;
        await video.current.play().catch(() => {});
        setReady(true);
        const all = await navigator.mediaDevices.enumerateDevices();
        setSeveral(all.filter((d) => d.kind === "videoinput").length > 1);
      })
      .catch((e) => { if (!stopped) setError(ERRORS[e.name] || "The camera could not start. Upload a photo instead."); });
    return () => { stopped = true; stream?.getTracks().forEach((t) => t.stop()); };
  }, [facing]);

  function shoot() {
    const v = video.current, c = document.createElement("canvas");
    c.width = v.videoWidth;
    c.height = v.videoHeight;
    c.getContext("2d").drawImage(v, 0, 0);
    c.toBlob((b) => b && onCapture(new File([b], "camera.jpg", { type: "image/jpeg" })), "image/jpeg", 0.95);
  }
  return (
    <Dialog title="Take a photo" onClose={onCancel}>
      <h2>Take a photo</h2>
      <p>{error ? "" : "Face a window, remove make-up and hold still."}</p>
      {error ? <p className="note bad" role="alert"><span>{error}</span></p> : (
        <div className="camera"><video ref={video} playsInline muted className={facing === "user" ? "mirror" : ""} /><i aria-hidden="true" /></div>
      )}
      <div className="actions between">
        <button className="btn ghost" onClick={onCancel}>Cancel</button>
        {!error && <button className="shutter" aria-label="Take photo" disabled={!ready} onClick={shoot} />}
        {several ? <button className="btn ghost" onClick={() => setFacing(facing === "user" ? "environment" : "user")}><SwitchCamera size={18} />Switch</button> : <span className="btn ghost gone" aria-hidden="true">Cancel</span>}
      </div>
    </Dialog>
  );
}
