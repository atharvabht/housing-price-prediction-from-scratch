import matplotlib.pyplot as plt

def plot_loss(losses):
    plt.plot(losses)
    plt.title("Cost Function Convergence")
    plt.xlabel("Iterations")
    plt.ylabel("MSE")
    plt.show()


def plot_regression(x, y, y_pred, ci):
    plt.scatter(x, y, s=10)
    plt.plot(x, y_pred, color="red")
    plt.fill_between(x, y_pred - ci, y_pred + ci, alpha=0.2)
    plt.xlabel("Area")
    plt.ylabel("Price")
    plt.title("Regression Line with Confidence Band")
    plt.show()


def plot_residuals(x, residuals):
    plt.scatter(x, residuals)
    plt.axhline(0, color="red")
    plt.xlabel("Area")
    plt.ylabel("Residual")
    plt.title("Residual Plot")
    plt.show()
