import tkinter as tk
from tkinter import messagebox, ttk
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


def generar_dataset():
    np.random.seed(42)
python app_credito.py
    data = {
        "Edad": np.random.randint(18, 70, 500),
        "Ingresos": np.random.randint(800, 5000, 500),
        "Monto Credito": np.random.randint(500, 20000, 500),
        "Años Empleo": np.random.randint(0, 30, 500),
        "Historial Crediticio": np.random.randint(0, 2, 500)
    }

    df = pd.DataFrame(data)

    df["Aprobado"] = (
        (df["Ingresos"] > 2000) &
        (df["Historial Crediticio"] == 1) &
        (df["Monto Credito"] < df["Ingresos"] * 5)
    ).astype(int)

    return df


def entrenar_modelo(df):
    X = df.drop("Aprobado", axis=1)
    y = df["Aprobado"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    modelo = LogisticRegression(max_iter=1000)
    modelo.fit(X_train, y_train)

    pred = modelo.predict(X_test)
    acc = accuracy_score(y_test, pred)

    print(f"Precisión del modelo: {acc:.2f}")

    return modelo, X.columns


def ajustar_por_banco(probabilidad, banco):
    reglas = {
        "BCP": probabilidad - 0.10,
        "Interbank": probabilidad + 0.05,
        "BBVA": probabilidad,
        "Scotiabank": probabilidad - 0.05,
        "BanBif": probabilidad + 0.10
    }

    return max(0, min(1, reglas.get(banco, probabilidad)))


class AppCredito:

    def __init__(self, root, modelo, columnas):
        self.root = root
        self.modelo = modelo
        self.columnas = columnas
        self.entradas = {}

        self.placeholders = {
            "Edad": "Ej: 25",
            "Ingresos": "Ej: 3000",
            "Monto Credito": "Ej: 10000",
            "Años Empleo": "Ej: 3",
            "Historial Crediticio": "0 = Malo | 1 = Bueno"
        }

        self.root.title("Evaluador de Crédito")
        self.root.geometry("450x520")
        self.root.configure(bg="#f0f4f7")

        self.crear_interfaz()

    def crear_interfaz(self):
        titulo = tk.Label(
            self.root,
            text="Evaluación de Crédito",
            font=("Arial", 18, "bold"),
            bg="#f0f4f7",
            fg="#1f4e79"
        )
        titulo.pack(pady=15)

        frame = tk.Frame(self.root, bg="#f0f4f7")
        frame.pack(pady=10)

        for col in self.columnas:
            fila = tk.Frame(frame, bg="#f0f4f7")
            fila.pack(fill="x", pady=6)

            tk.Label(
                fila,
                text=col,
                width=20,
                anchor="w",
                bg="#f0f4f7",
                font=("Arial", 10, "bold")
            ).pack(side="left")

            entry = tk.Entry(fila, fg="gray")
            entry.pack(side="right", expand=True, fill="x")

            placeholder = self.placeholders.get(col, "")
            entry.insert(0, placeholder)

            entry.bind("<FocusIn>", lambda e, ent=entry, ph=placeholder: self.clear_placeholder(ent, ph))
            entry.bind("<FocusOut>", lambda e, ent=entry, ph=placeholder: self.add_placeholder(ent, ph))

            self.entradas[col] = entry

        tk.Label(
            self.root,
            text="Selecciona Banco:",
            bg="#f0f4f7",
            font=("Arial", 10, "bold")
        ).pack(pady=10)

        self.banco = ttk.Combobox(
            self.root,
            values=["BCP", "Interbank", "BBVA", "Scotiabank", "BanBif"],
            state="readonly"
        )
        self.banco.pack()
        self.banco.current(0)

        boton = tk.Button(
            self.root,
            text="Evaluar Crédito",
            bg="#1f77b4",
            fg="white",
            font=("Arial", 12, "bold"),
            padx=10,
            pady=5,
            command=self.evaluar_credito
        )
        boton.pack(pady=25)

    def clear_placeholder(self, entry, placeholder):
        if entry.get() == placeholder:
            entry.delete(0, tk.END)
            entry.config(fg="black")

    def add_placeholder(self, entry, placeholder):
        if entry.get() == "":
            entry.insert(0, placeholder)
            entry.config(fg="gray")

    def evaluar_credito(self):
        try:
            valores = []

            for col in self.columnas:
                valor_texto = self.entradas[col].get()

                if valor_texto == self.placeholders.get(col):
                    raise ValueError("Completa todos los campos")

                valor = float(valor_texto)
                valores.append(valor)

            datos = pd.DataFrame([valores], columns=self.columnas)

            prob = self.modelo.predict_proba(datos)[0][1]
            banco = self.banco.get()

            prob_ajustada = ajustar_por_banco(prob, banco)

            if prob_ajustada >= 0.5:
                mensaje = f"🏦 {banco}\n✅ Crédito Aprobado\nProbabilidad: {prob_ajustada:.2f}"
            else:
                mensaje = f"🏦 {banco}\n❌ Crédito Rechazado\nProbabilidad: {prob_ajustada:.2f}"

            messagebox.showinfo("Resultado", mensaje)

        except ValueError:
            messagebox.showerror("Error", "Verifica los datos ingresados")
        except Exception as e:
            messagebox.showerror("Error", str(e))


def main():
    try:
        df = generar_dataset()
        modelo, columnas = entrenar_modelo(df)

        root = tk.Tk()
        app = AppCredito(root, modelo, columnas)
        root.mainloop()

    except Exception as e:
        print(f"Error general: {e}")


if __name__ == "__main__":
    main()
