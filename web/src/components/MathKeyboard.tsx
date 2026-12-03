interface KeyDef {
  label: string;
  token: string;
  variant?: "fn" | "op" | "num" | "action";
  title?: string;
}

const KEY_ROWS: KeyDef[][] = [
  [
    { label: "sin", token: "sin()", variant: "fn", title: "Seno" },
    { label: "cos", token: "cos()", variant: "fn", title: "Coseno" },
    { label: "tan", token: "tan()", variant: "fn", title: "Tangente" },
    { label: "ln", token: "ln()", variant: "fn", title: "Logaritmo natural" },
    { label: "√x", token: "sqrt()", variant: "fn", title: "Raíz cuadrada" },
    { label: "|x|", token: "abs()", variant: "fn", title: "Valor absoluto" },
    { label: "π", token: "pi", variant: "fn", title: "Constante pi" },
    { label: "e", token: "e", variant: "fn", title: "Número de Euler" },
  ],
  [
    { label: "7", token: "7", variant: "num" },
    { label: "8", token: "8", variant: "num" },
    { label: "9", token: "9", variant: "num" },
    { label: "(", token: "(", variant: "op" },
    { label: ")", token: ")", variant: "op" },
    { label: "x²", token: "^2", variant: "op", title: "Al cuadrado" },
    { label: "xʸ", token: "^", variant: "op", title: "Potencia" },
    { label: "÷", token: "/", variant: "op", title: "División" },
  ],
  [
    { label: "4", token: "4", variant: "num" },
    { label: "5", token: "5", variant: "num" },
    { label: "6", token: "6", variant: "num" },
    { label: "x", token: "x", variant: "fn" },
    { label: "y", token: "y", variant: "fn" },
    { label: "×", token: "*", variant: "op", title: "Multiplicación" },
    { label: "−", token: "-", variant: "op", title: "Resta" },
    { label: "+", token: "+", variant: "op", title: "Suma" },
  ],
  [
    { label: "1", token: "1", variant: "num" },
    { label: "2", token: "2", variant: "num" },
    { label: "3", token: "3", variant: "num" },
    { label: "0", token: "0", variant: "num" },
    { label: ".", token: ".", variant: "num" },
    { label: "=", token: "=", variant: "op" },
    { label: "⌫", token: "DEL", variant: "action", title: "Borrar carácter" },
    { label: "AC", token: "AC", variant: "action", title: "Limpiar todo" },
  ],
];

interface MathKeyboardProps {
  onKey: (token: string) => void;
  disabled?: boolean;
}

export function MathKeyboard({ onKey, disabled = false }: MathKeyboardProps) {
  return (
    <div
      className="math-keyboard"
      role="group"
      aria-label="Teclado matemático interactivo"
    >
      {KEY_ROWS.map((row, rowIdx) => (
        <div key={rowIdx} className="kb-row">
          {row.map((key) => (
            <button
              key={key.label}
              type="button"
              className={`kb-key kb-${key.variant ?? "num"}`}
              title={key.title ?? key.label}
              disabled={disabled}
              onClick={() => onKey(key.token)}
            >
              {key.label}
            </button>
          ))}
        </div>
      ))}
    </div>
  );
}
