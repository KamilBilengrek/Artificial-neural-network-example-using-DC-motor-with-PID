import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential, load_model 
from tensorflow.keras.layers import Dense


def get_values(results): 
    P_results = []
    I_results = []
    D_results = []
    
    for i in range(0, 24):
        P_results.append(results[0][i][0]) 
        I_results.append(results[0][i][1])
        D_results.append(results[0][i][2])

    P_results = np.array(P_results_ann, dtype=float)
    I_results = np.array(I_results_ann, dtype=float)
    D_results = np.array(D_results_ann, dtype=float)

    return P_results, I_results, D_results


def draw_plots(y, y1, titlee):
    plt.figure()
    plt.plot(range(0, 24), y, label="SSN", color="r")
    plt.plot(range(0, 24), y1, label="AG", color="b", linestyle="--")
    plt.title(titlee)
    plt.legend()
    plt.savefig(f"{titlee}.png")


def motor_DC(P, I, D, T=5, dt=0.001):
    predkosc = 0
    w = 0
    ia = 0
    Ua = 24
    w_dot = 0
    w_dot_prev = 0
    ia_dot = 0
    ia_dot_prev = 0
    
    # P = 1, I = 0.01, D=0.005
    
    # DC motor constants
    m_op = 0.15
    J = 0.0018
    k = 0.056
    Ra = 2
    La = 0.002
    
    dt = 0.001
    
    e = 0
    e_sum = 0
    e_last = 0
    predkosc_zadana = 1000
    
    time = np.arange(0, T, dt)
    response = np.zeros_like(time)
    
    for i in range(1, len(time)):
        # dc motor
        ia_dot = (Ua - k * w - ia * Ra)/La
        ia = ia + ((ia_dot + ia_dot_prev)/2)*dt
        ia_dot_prev=ia_dot
        w_dot=(k*ia-m_op)/J
        w=w+((w_dot+w_dot_prev)/2)*dt
        w_dot_prev=w_dot
        predkosc=w*60/(2*3.14)
        
        # PID regulator
        response[i]= predkosc
        e = predkosc_zadana - predkosc
        e_sum=e_sum + e
        
        Ua= P*e + I*e_sum + D*(e-e_last)

    return time, response


# function to load data from a .txt file
# input data file format: [dane wejsciowe [m_op, J, k, Ra, La]]
# output data file format: [dane wyjsciowe [P I D]]
def load_data(input_file = "wejscie.txt", output_file = "wyjscie.txt"):
    input_array = []
    output_array = []

    with open(input_file) as f:
        for line in f.readlines():
            last_occurance = line.index(']]')
            first_occurance = line.index(' [')
            formatted_line = line[first_occurance+2:last_occurance]
            input_array.append(formatted_line)
            
    with open(output_file) as f:
        for line in f.readlines():
            last_occurance = line.index(']]')
            first_occurance = line.index(' [')
            formatted_line = line[first_occurance+2:last_occurance]
            output_array.append(formatted_line)
            
    # parsing elements into float data type
    for item in input_array:
        input_array = list(map(float, item.split(", ")))

    for item in output_array:
        output_array = list(map(float, item.split()))
        
    return input_array, output_array
     
 
X, Y = load_data()

# parsing array into a numpy float data type array
X_test = np.array([X], dtype=float)  # test sample 

Y_data = np.array([Y], dtype=float)

# train sets
X_train = np.array(X, dtype=float)
Y_train = np.array(Y, dtype=float) 

# training the model
model = Sequential()
model.add(Dense(units=120, activation='sigmoid', input_shape=(5,)))  # input layer
model.add(Dense(units=400, activation='sigmoid'))  # hidden layer 
model.add(Dense(units=3, activation='sigmoid'))  # output lasey 

model.compile(loss='binary_crossentropy' , optimizer='sgd') 
model.fit(X_train, Y_train, epochs=2000, batch_size=30) 

model.save('my_tf_model_650_20000.h5')


model = load_model('my_tf_model_650_20000.h5')
results = []
for motor in X_test:    
    results.append(model.predict(X_test[0]))

results = np.array(results, dtype=float)

# get PID values from ann and ga
P_results_ann = []
I_results_ann = []
D_results_ann = []

P_results_ann, I_results_ann, D_results_ann = get_values(results)

P_results_ag = []
I_results_ag = []
D_results_ag = []

P_results_ga, I_results_ga, D_results_ga = get_values(Y_data)

# comparing PID values generated from ag and ann
draw_plots(P_results_ann, P_results_ag, "P")
draw_plots(I_results_ann, I_results_ag, "I")
draw_plots(D_results_ann, D_results_ag, "D")

# using PID values from ga and ann
xpoints_ann, ypoints_ann = motor_DC(P_results_ann[0], I_results_ann[0], D_results_ann[0]);
xpoints, ypoints_ag = motor_DC(P_results_ag[0], I_results_ag[0], D_results_ag[0]);

# comparing ann pid values and ag pid values via chosen motor response on one plot
plt.figure()
plt.plot(xpoints, ypoints_ann, label="Artifical Neural Network", color="b")
plt.plot(xpoints, ypoints_ag, label="Genetic Algorithm", color="r", linestyle="--")
plt.axhline(1000, color='k', linestyle='--', label="Setpoint")
plt.legend()
plt.title("ANN and GA comparison")
plt.savefig("comparison.png")
