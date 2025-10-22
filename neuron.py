import math

# Функція активації нейрона
def relu(x):
    return max(0, x)

def sigmoid(x):
    return 1 / (1 + math.exp(-x))

def tanh(x):
    return math.tanh(x)

# Клас нейрон
class Neuron:
    def __init__(self, weights, bias, activation='relu'):
        self.weights = weights # Список ваг [w1, w2, ..., wn]
        self.bias = bias # bias
        # Вибір функції активації
        if activation == 'relu':
            self.activation = relu
        elif activation == 'sigmoid':
            self.activation = sigmoid
        elif activation == 'tanh':
            self.activation = tanh
        else:
            raise ValueError('Invalid activation')

    def forward(self, inputs):
        # 1) Зважене сумування
        z = sum(w*x for w, x in zip(self.weights, inputs)) + self.bias
        # 2) Функція активації
        y = self.activation(z)
        return y

# # Приклад використання
print(" === Example with using one neuron === ")
inputs0 = [0.5, 0.2, 0.1] # вхідні значення  x1, x2, x3
weights0 = [0.4, 0.7, 0.2] # ваги w1, w2, w3
bias0 = 0.1
if len(inputs0) != len(weights0):
    print('`input` and `weights` must have same length.')
    raise ValueError('`input` and `weights` must have same length.')
else:
    neuron0 = Neuron(weights0, bias0, activation='relu')
    output0 = neuron0.forward(inputs0)
    print(f"Result of neuron work with `relu` activation: {output0}")

# Створимо функцію для запуску навчання Нейрона з різними даними, яка приймає `weights` і 'input` як аргументи
def RunNeuron(inputs, weights, bias, activation='relu', neuronName=''):
    if len(inputs) != len(weights):
        print('`input` and `weights` must have same length.')
        raise ValueError('`input` and `weights` must have same length.')
    else:
        neuron = Neuron(weights, bias, activation=activation)
        output = neuron.forward(inputs)
        print(f"Result of work neuron `{neuronName}` with `{activation}` activation: {output}")

# Змінимо функцію активації, щоб подивитись, як це впливає на вихід нейрона
RunNeuron(inputs0, weights0, bias0, activation='sigmoid')
RunNeuron(inputs0, weights0, bias0, activation='tanh')

print(" === Work with different inputs and weights === ")
inputs1 = [0.5, 0.2, 0.1]
inputs2 = [0.4, 0.7, 0.2]
inputs3 = [0.5, 0.8, 0.3]
weights1 = [0.4, 0.5, 0.2]
weights2 = [0.6, 0.7, 0.2]
weights3 = [0.3, 0.1, 0.8]
bias1 = 0.1
bias2 = 0.2
bias3 = 0.3
print(f"`inputs1` are {inputs1}")
print(f"`inputs2` are {inputs2}")
print(f"`inputs3` are {inputs3}")
print(f"`weights1` are {weights1}")
print(f"`weights2` are {weights2}")
print(f"`weights3` are {weights3}")
print(f"`bias1` are {bias1}")
print(f"`bias2` are {bias2}")
print(f"`bias3` are {bias3}")
RunNeuron(inputs1, weights1, bias1, activation='relu')
RunNeuron(inputs2, weights2, bias2, activation='relu')
RunNeuron(inputs3, weights3, bias3, activation='relu')
print("Info about weights: Weights are like factors that affect how much influence one part of the network has on another. When a neural network processes information, it uses these weights to determine how much to value each input. If a weight is high, it means the input is very important for the decision the network is making. If it’s low, the input has less effect. Changing the weights during training helps the network improve its predictions.")
print("Info about biases: Biases add flexibility to the model. They allow the network to adjust its predictions even if all the inputs might be low. It’s like giving the network an extra push to change its output. The bias helps the model shift in the right direction when it gets a little off track")

# Modelling of layer of three neurons
print(f"Modelling of layer with three neurons")
print(f"Lets use inputs1 `{inputs1}` and different weights, biases adn activation functions for this purpose.")
RunNeuron(inputs1, weights1, bias1, activation='relu', neuronName='Neuron1')
RunNeuron(inputs1, weights2, bias2, activation='sigmoid', neuronName='Neuron2')
RunNeuron(inputs1, weights3, bias3, activation='tanh', neuronName='Neuron3')
print(f"Outputs are different because we were using different weights, biases and activation functions, that affects result.")


