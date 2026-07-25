import { useRef, useState } from "react";

interface Props {
  label: string;
  hint: string;
  multiple?: boolean;
  files: File[];
  onChange: (files: File[]) => void;
}

/** A drop zone that also works as a plain file picker. */
export function FilePicker({ label, hint, multiple = false, files, onChange }: Props) {
  const input = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);

  const accept = (list: FileList | null) => {
    if (!list) return;
    const images = Array.from(list).filter((file) => file.type.startsWith("image/"));
    if (images.length) onChange(multiple ? images : images.slice(0, 1));
  };

  return (
    <div className="picker">
      <div className="picker-head">
        <h2>{label}</h2>
        {files.length > 0 && (
          <button className="link" onClick={() => onChange([])} type="button">
            clear
          </button>
        )}
      </div>

      <div
        className={`dropzone${dragging ? " dragging" : ""}${files.length ? " filled" : ""}`}
        onClick={() => input.current?.click()}
        onDragOver={(event) => {
          event.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(event) => {
          event.preventDefault();
          setDragging(false);
          accept(event.dataTransfer.files);
        }}
      >
        {files.length === 0 ? (
          <p className="hint">{hint}</p>
        ) : (
          <ul className="filelist">
            {files.map((file) => (
              <li key={file.name}>
                <img alt="" src={URL.createObjectURL(file)} />
                <span>{file.name}</span>
              </li>
            ))}
          </ul>
        )}
      </div>

      <input
        hidden
        ref={input}
        type="file"
        accept="image/*"
        multiple={multiple}
        onChange={(event) => accept(event.target.files)}
      />
    </div>
  );
}
