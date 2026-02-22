import numpy as np
from scipy.interpolate import CubicSpline
from scipy.integrate import quad
import matplotlib.pyplot as plt
import csv
import warnings
from fractions import Fraction

class NaturalInterpolator:
    """
    A class for natural cubic spline interpolation of 2D points.

    This class provides methods to fit a natural cubic spline to given points,
    evaluate the spline at specific points, compute a smoothness measure,
    and plot the interpolation along with a comparison to high-degree polynomial
    interpolation.
    """

    def __init__(self):
        """
        Initialize the interpolator.

        Attributes:
            points (list): Sorted list of (x, y) tuples.
            spline (CubicSpline): The fitted natural cubic spline.
        """
        self.points = None
        self.spline = None

    @staticmethod
    def load_points_from_csv(file_path):
        """
        Load points from a CSV file.

        Assumes the CSV has two columns: x, y, with header or no header.
        Skips non-numeric rows.

        Args:
            file_path (str): Path to the CSV file.

        Returns:
            list of tuples: List of (x, y) points.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file has invalid format or no valid points.
        """
        points = []
        try:
            with open(file_path, 'r') as csvfile:
                reader = csv.reader(csvfile)
                for row in reader:
                    if len(row) >= 2:
                        try:
                            x = float(row[0])
                            y = float(row[1])
                            points.append((x, y))
                        except ValueError:
                            continue  # Skip invalid rows
        except FileNotFoundError:
            raise FileNotFoundError(f"CSV file not found: {file_path}")
        
        if not points:
            raise ValueError("No valid points found in the CSV file.")
        
        return points

    def fit(self, points):
        """
        Fit a natural cubic spline to the given points.

        Args:
            points (list of tuples): List of (x, y) points. Will be sorted by x.

        Raises:
            ValueError: If fewer than 2 points, fewer than 10 distinct x-values,
                        or if duplicate x-values are present.
        """
        if len(points) < 2:
            raise ValueError("At least 2 points are required for interpolation.")

        self.points = sorted(points, key=lambda p: p[0])
        x_values = [p[0] for p in self.points]
        
        # Check for duplicate x-values (CubicSpline requires strictly increasing x)
        if len(set(x_values)) != len(x_values):
            raise ValueError("Duplicate x-values are not permitted for CubicSpline interpolation.")

        if len(set(x_values)) < 10:
            raise ValueError("At least 10 distinct x-values are required for meaningful interpolation.")

        x = np.array(x_values)
        y = np.array([p[1] for p in self.points])

        self.spline = CubicSpline(x, y, bc_type='natural')

    def evaluate(self, x):
        """
        Evaluate the spline at the given x value(s).

        Args:
            x (float or array-like): x value(s) to evaluate.

        Returns:
            float or ndarray: Interpolated y value(s).

        Raises:
            ValueError: If the spline has not been fitted.
        """
        if self.spline is None:
            raise ValueError("Spline not fitted. Call fit() first.")
        return self.spline(x)

    def smoothness_measure(self):
        """
        Compute the integral of the squared second derivative as a smoothness measure.

        This measure quantifies the total curvature variation. Lower values indicate
        smoother curves. The second derivative represents curvature, and minimizing
        the integral of its square minimizes total curvature variation.

        Returns:
            float: The smoothness measure.

        Raises:
            ValueError: If the spline has not been fitted.
        """
        if self.spline is None:
            raise ValueError("Spline not fitted. Call fit() first.")

        second_deriv = self.spline.derivative(2)
        def squared_second_deriv(t):
            return (second_deriv(t)) ** 2

        total_integral = 0.0
        
        # Integrate piecewise segment-by-segment to bypass scipy.integrate.quad's 50-point limit
        # This is highly accurate and safely evaluates each polynomial piece.
        for i in range(len(self.points) - 1):
            x_start = self.points[i][0]
            x_end = self.points[i+1][0]
            segment_integral, _ = quad(squared_second_deriv, x_start, x_end)
            total_integral += segment_integral
            
        return total_integral

    @staticmethod
    def _format_term(coeff, power, x_i, is_latex=False):
        """Helper method to format a polynomial term using fractions."""
        if abs(coeff) < 1e-10:
            return None
        
        frac_c = Fraction(coeff).limit_denominator(100000)
        sign = "+" if frac_c > 0 else "-"
        num_c = abs(frac_c.numerator)
        den_c = frac_c.denominator
        
        # Format the coefficient
        if den_c == 1:
            c_str = f"{num_c}"
        else:
            c_str = f"\\frac{{{num_c}}}{{{den_c}}}" if is_latex else f"{num_c}/{den_c}"
            
        # Omit '1' if it's attached to an x term (e.g., 1x^2 -> x^2)
        if c_str == "1" and power > 0:
            c_str = ""
            
        # Format the (x - x_i) part
        frac_xi = Fraction(x_i).limit_denominator(100000)
        if frac_xi == 0:
            x_str = ""
            if power > 0:
                x_str = f"x^{power}" if power > 1 else "x"
        else:
            xi_sign = "-" if frac_xi > 0 else "+"
            num_xi = abs(frac_xi.numerator)
            den_xi = frac_xi.denominator
            if den_xi == 1:
                xi_val = f"{num_xi}"
            else:
                xi_val = f"\\frac{{{num_xi}}}{{{den_xi}}}" if is_latex else f"{num_xi}/{den_xi}"
            
            x_str = f"(x {xi_sign} {xi_val})"
            if power > 1:
                x_str += f"^{power}"
            elif power == 0:
                x_str = ""
        
        return f"{sign} {c_str}{x_str}".replace("  ", " ").strip()

    @staticmethod
    def _format_bound(val, is_latex=False):
        """Helper method to format domain boundaries using fractions."""
        frac = Fraction(val).limit_denominator(100000)
        if frac.denominator == 1:
            return str(frac.numerator)
        if is_latex:
            sign = "-" if frac.numerator < 0 else ""
            return f"{sign}\\frac{{{abs(frac.numerator)}}}{{{frac.denominator}}}"
        return f"{frac.numerator}/{frac.denominator}"

    @staticmethod
    def _format_poly_term(coeff, power, is_latex=False):
        """Helper method to format polynomial terms using scientific notation for very small/large coefficients."""
        if abs(coeff) < 1e-30:
            return None
            
        # Format coefficient
        if 1e-4 <= abs(coeff) < 1e4:
            c_str = f"{abs(coeff):.4f}"
        else:
            if is_latex:
                base, exp = f"{abs(coeff):.4e}".split('e')
                c_str = f"{base} \\times 10^{{{int(exp)}}}"
            else:
                c_str = f"{abs(coeff):.4e}"
                
        sign = "+" if coeff > 0 else "-"
        
        if c_str == "1.0000" and power > 0:
            c_str = ""
            
        # Format x part
        if power == 0:
            x_str = ""
        elif power == 1:
            x_str = "x"
        else:
            x_str = f"x^{power}"
            
        return f"{sign} {c_str}{x_str}".replace("  ", " ").strip()

    def print_function_expression(self):
        """
        Print the piecewise polynomial expressions for the natural cubic spline using fractions.
        """
        if self.spline is None:
            raise ValueError("Spline not fitted. Call fit() first.")
            
        print("\n=== Natural Cubic Spline Piecewise Expressions ===")
        for i in range(len(self.points) - 1):
            x_i = self.points[i][0]
            x_next = self.points[i+1][0]
            
            a, b, c, d = self.spline.c[:, i]
            
            terms = []
            for coeff, power in [(a, 3), (b, 2), (c, 1), (d, 0)]:
                term = self._format_term(coeff, power, x_i, is_latex=False)
                if term:
                    terms.append(term)
                    
            if not terms:
                terms.append("0")
                
            expr = " ".join(terms).strip()
            if expr.startswith('+ '):
                expr = expr[2:]
            elif expr.startswith('+'):
                expr = expr[1:]
                
            xi_str = self._format_bound(x_i, is_latex=False)
            xnext_str = self._format_bound(x_next, is_latex=False)
                
            print(f"[{xi_str} <= x <= {xnext_str}]: S(x) = {expr}")
        print("================================================\n")

    def save_latex(self, filename="spline_expressions.txt", poly_coeffs=None):
        """
        Save the piecewise polynomial expressions and optionally the high-degree
        polynomial to a text file in LaTeX format.
        """
        if self.spline is None:
            raise ValueError("Spline not fitted. Call fit() first.")
            
        with open(filename, 'w', encoding='utf-8') as f:
            f.write("% Natural Cubic Spline\n")
            f.write("\\[\nS(x) = \\begin{cases}\n")
            for i in range(len(self.points) - 1):
                x_i = self.points[i][0]
                x_next = self.points[i+1][0]
                
                a, b, c, d = self.spline.c[:, i]
                
                terms = []
                for coeff, power in [(a, 3), (b, 2), (c, 1), (d, 0)]:
                    term = self._format_term(coeff, power, x_i, is_latex=True)
                    if term:
                        terms.append(term)
                        
                if not terms:
                    terms.append("0")
                    
                expr = " ".join(terms).strip()
                if expr.startswith('+ '):
                    expr = expr[2:]
                elif expr.startswith('+'):
                    expr = expr[1:]
                    
                xi_str = self._format_bound(x_i, is_latex=True)
                xnext_str = self._format_bound(x_next, is_latex=True)
                    
                # Format as LaTeX table row for the cases environment
                f.write(f"{expr}, & {xi_str} \\le x \\le {xnext_str} \\\\\n")
                
            f.write("\\end{cases}\n\\]\n")

            if poly_coeffs is not None:
                f.write("\n% High-degree Polynomial\n")
                f.write("\\[\nP(x) = ")
                
                degree = len(poly_coeffs) - 1
                poly_terms = []
                for i, coeff in enumerate(poly_coeffs):
                    power = degree - i
                    term = self._format_poly_term(coeff, power, is_latex=True)
                    if term:
                        poly_terms.append(term)
                        
                if not poly_terms:
                    poly_terms.append("0")
                    
                poly_expr = " ".join(poly_terms).strip()
                if poly_expr.startswith('+ '):
                    poly_expr = poly_expr[2:]
                elif poly_expr.startswith('+'):
                    poly_expr = poly_expr[1:]
                    
                f.write(poly_expr + "\n\\]\n")

        print(f"LaTeX expressions successfully saved to '{filename}'\n")

    def plot(self):
        """
        Plot the natural cubic spline, high-degree polynomial interpolation,
        and original points.

        The plot compares the spline (smooth) with the polynomial (potentially oscillatory)
        to illustrate the Runge phenomenon.
        """
        if self.spline is None:
            raise ValueError("Spline not fitted. Call fit() first.")

        x_points = [p[0] for p in self.points]
        y_points = [p[1] for p in self.points]

        # High-degree polynomial for comparison (suppress RankWarning for high degrees)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            poly_coeffs = np.polyfit(x_points, y_points, len(x_points) - 1)
            
        poly = np.poly1d(poly_coeffs)

        # Generate evaluation points
        x_eval = np.linspace(min(x_points), max(x_points), 500)
        y_spline = self.spline(x_eval)
        y_poly = poly(x_eval)

        # Plot with modern design
        fig, ax = plt.subplots(figsize=(11, 7), facecolor='#f8f9fa')
        ax.set_facecolor('#ffffff')
        
        # Limit the y-axis to focus on the interpolation range
        y_min, y_max = min(y_points), max(y_points)
        y_range = y_max - y_min
        
        if y_range == 0:
            y_range = 1.0  # Prevent ValueError if all y-values are identical
            
        ax.set_ylim(y_min - y_range * 0.2, y_max + y_range * 0.2)

        # Spline: Thick and semi-transparent so the underlying polynomial remains visible
        ax.plot(x_eval, y_spline, label='Natural Cubic Spline', color='#3b82f6', linewidth=6, alpha=0.4)
        
        # Polynomial: Sharp dashed line
        ax.plot(x_eval, y_poly, label='High-degree Polynomial', color='#ef4444', linestyle='--', linewidth=2.5)
        
        # Original points: Modern large markers
        ax.scatter(x_points, y_points, color='#10b981', edgecolor='#047857', s=80, linewidth=1.5, label='Original Points', zorder=5)
        
        # Aesthetics configuration
        ax.set_xlabel('x axis', fontsize=12, fontweight='bold', color='#495057')
        ax.set_ylabel('y axis', fontsize=12, fontweight='bold', color='#495057')
        ax.set_title('Natural Cubic Spline vs High-degree Polynomial', fontsize=16, fontweight='bold', color='#212529', pad=15)
        
        # Modern subtle grid and spines
        ax.grid(color='#e9ecef', linestyle='-', linewidth=1.5)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#ced4da')
        ax.spines['bottom'].set_color('#ced4da')
        
        ax.tick_params(colors='#495057', labelsize=11)
        
        legend = ax.legend(fontsize=12, frameon=True, loc='best')
        legend.get_frame().set_facecolor('#ffffff')
        legend.get_frame().set_edgecolor('#ced4da')

        plt.tight_layout()
        plt.show()

# Example usage
if __name__ == "__main__":
    # Load points from CSV file
    csv_file = 'points.csv'
    try:
        points = NaturalInterpolator.load_points_from_csv(csv_file)
        print(f"Loaded {len(points)} points from {csv_file}.")
    except FileNotFoundError as e:
        print(f"CSV file '{csv_file}' not found.")
        print("Using sample points (Runge's function) instead to properly demonstrate the Runge phenomenon.")
        # Runge's function: f(x) = 1 / (1 + 25 * x^2) over the interval [-1, 1]
        x_vals = np.linspace(-1, 1, 11)
        points = [(float(x), 1.0 / (1.0 + 25.0 * x**2)) for x in x_vals]
    except ValueError as e:
        print(f"Error loading points: {e}")
        exit(1)

    # Create interpolator
    interpolator = NaturalInterpolator()

    # Fit the spline
    try:
        interpolator.fit(points)
        print("\nSpline fitted successfully.")
    except ValueError as e:
        print(f"Error fitting spline: {e}")
        exit(1)

    # Evaluate at some sample points dynamically relative to the domain
    x_min, x_max = interpolator.points[0][0], interpolator.points[-1][0]
    eval_x1 = x_min + (x_max - x_min) * 0.25
    eval_x2 = x_min + (x_max - x_min) * 0.85
    val_1 = interpolator.evaluate(eval_x1)
    val_2 = interpolator.evaluate(eval_x2)
    print(f"Value at x={eval_x1:.4f}: {val_1:.4f}")
    print(f"Value at x={eval_x2:.4f}: {val_2:.4f}")

    # Smoothness measure
    spline_smoothness = interpolator.smoothness_measure()
    print(f"\nSpline smoothness measure (integral of squared 2nd derivative): {spline_smoothness:.2f}")

    # Print the function expressions
    interpolator.print_function_expression()
    
    # Compare with polynomial (Calculate first to pass to save_latex)
    x_points = [p[0] for p in interpolator.points]
    y_points = [p[1] for p in interpolator.points]
    
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        poly_coeffs = np.polyfit(x_points, y_points, len(x_points) - 1)
        
    # Save expressions to a txt file in LaTeX format
    interpolator.save_latex("spline_expressions.txt", poly_coeffs=poly_coeffs)

    poly = np.poly1d(poly_coeffs)
    poly_second_deriv = poly.deriv(2)
    
    def squared_poly_second_deriv(t):
        return (poly_second_deriv(t)) ** 2
        
    poly_smoothness, _ = quad(squared_poly_second_deriv, x_points[0], x_points[-1])
    print(f"Polynomial smoothness measure: {poly_smoothness:.2f}")
    
    # Safely calculate ratio to prevent division by zero
    if spline_smoothness < 1e-10:
        print("Spline smoothness measure is effectively 0 (the curve is a straight line).")
    else:
        ratio = poly_smoothness / spline_smoothness
        print(f"The Natural Cubic Spline is smoother by a factor of: {ratio:.2f}")

    # Plot the results
    interpolator.plot()