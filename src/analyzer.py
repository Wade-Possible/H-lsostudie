import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from src.stats_analysis import decript_stat

class HelathAnalyzer:
    """Klass för att analysera hälsodata med beskrivande statistik och linjär regression."""

    def __init__(self, df: pd.DataFrame) -> None:
        self.df = df.copy()
        self.slope: float | None = None
        self.intercept: float | None = None
        self.r_squared: float | None = None

    def summary_stats(self, columns: list[str] | None = None) -> pd.DataFrame:
        """Anropa decript_stat från stats_analysis för beskrivande statistik"""
        return decript_stat(self.df, columns)

    def linear_regression(self, x_col: str = "age", y_col: str = "systolic_bp") -> dict[str, float]:
        """Anpassar en enkel linjär regression (y = k*x + m) med matrisalgebra"""
        clean_df = self.df[[x_col, y_col]].dropna()
        x = clean_df[x_col].to_numpy()
        y = clean_df[y_col].to_numpy()

        # Skapar designmatris X med en kolumn av ettor för interceptet
        X = np.column_stack([np.ones(len(x)), x])

        #Löser normalekvationen med numpy
        beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        self.intercept = float(beta[0])
        self.slope = float(beta[1])

        #Beräkna förklaringsgraden
        y_pred = X @ beta
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        self.r_squared = float(1 - (ss_res / ss_tot))

        return {
            "intercept": self.intercept,
            "slope": self.slope,
            "r_squared": self.r_squared
        }

    def plot_regression(self, x_col: str = "age", y_col: str = "systolic_bp") -> None:
        """Ritar en spridningsdiagram med regressionlinje för sambandet mellan x_col och y_col"""
        if self.slope is None or self.intercept is None:
            self.linear_regression(x_col, y_col)

        fig, ax = plt.subplots(figsize=(8,5))
        sns.scatterplot(data=self.df, x=x_col, y=y_col, alpha=0.6, color="#31828B", ax=ax, label="Deltagare")

        x_vals = np.linspace(self.df[x_col].min(), self.df[x_col].max(), 100)
        y_vals = self.intercept + self.slope * x_vals
        ax.plot(
            x_vals, y_vals, 
            color="red", 
            linewidth=3, 
            label=f"Regressionlinje: y = {self.slope:.2f}x + {self.intercept:.1f} (R^2 = {self.r_squared:.2f})"
            )

        ax.set_title(f"Samband mellan {x_col} och {y_col}", fontweight="bold")
        ax.set_xlabel("Ålder (år)", fontweight="bold")
        ax.set_ylabel("Systoliskt blodtryck (mmHg)", fontweight="bold")
        ax.legend()
        plt.tight_layout()
        plt.show()
