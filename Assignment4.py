import numpy as np
from torch_gradient_computations_column_wise import *
import copy, pickle
import matplotlib.pyplot as plt


def plotSmoothLoss(smooth_loss, filename="smooth_loss.png"):
    plt.figure(figsize=(10, 5))
    plt.plot(smooth_loss)
    plt.xlabel("Update step")
    plt.ylabel("Smooth loss")
    plt.title("Smooth loss during training")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()


def readDataFile(book_dir:str="./", file_name:str = "goblet_book.txt"):
    book_path = book_dir + 'goblet_book.txt'
    fid = open(book_path, "r")
    book_data = fid.read()
    fid.close()
    return book_data


def getData():
    file_content = readDataFile()

    unique_chars = list(set(file_content))

    K = len(unique_chars) # input/output dim

    char_to_ind = {}
    ind_to_char = {}

    for i in range(K):
        char_to_ind[unique_chars[i]] = i
        ind_to_char[i] = unique_chars[i]

    return file_content, unique_chars, K, char_to_ind, ind_to_char

def softmax(score: np.array) -> np.array:
    return np.exp(score) /  np.sum(np.exp(score), axis=0) #!!!: 1.transpose * exp(score) = sum(exp(score))


def crossEntropyLoss(P, Y):
    return -np.log(np.dot(Y, P))


def relativeError(a, b):
    return np.max(np.abs(a - b) / np.maximum(1e-8, np.abs(a) + np.abs(b)))


def initParams(rng, K, m=100, eta=0.001, seq_length=25):

    RNN = {}
    RNN['m'] = m # hidden state dim
    RNN['eta'] = eta
    RNN['seq_length'] = seq_length # n

    RNN['b'] = np.zeros(shape=(m, 1))
    RNN['c'] = np.zeros(shape=(K, 1))

    RNN['U'] = (1/np.sqrt(2*K))*rng.standard_normal(size = (m, K))
    RNN['W'] = (1/np.sqrt(2*m))*rng.standard_normal(size = (m, m))
    RNN['V'] = (1/np.sqrt(m))*rng.standard_normal(size = (K, m))
    return RNN

def synthesize(RNN, h0, x0, n, rng):
    Y = np.zeros(shape=(x0.shape[0], n))
    ht = h0
    xt = x0
    for i in range(n):
        at = RNN["W"] @ ht + RNN["U"] @ xt + RNN['b']
        ht = np.tanh(at)
        ot = RNN["V"] @ ht + RNN['c']
        pt = softmax(ot)

        cp = np.cumsum(pt, axis=0)
        a = rng.uniform(size=1)
        ii = np.argmax(cp - a > 0)
        Y[ii, i] = 1
        xt = np.zeros(shape=(x0.shape[0], 1))
        xt[ii,0] = 1

    
    return Y

def initAdam(RNN):
    adamState = {
        "t": 0,
        "m": {"V": None, "W": None, "U": None, "b": None, "c": None}, 
        "v": {"V": None, "W": None, "U": None, "b": None, "c": None}
    }

    for k in ["V", "W", "U", "b", "c"]:
        adamState["m"][k] = np.zeros_like(RNN[k]) 
        adamState["v"][k] = np.zeros_like(RNN[k]) 

    return adamState



def forwardPass(RNN, X, Y, h_prev):

    n = X.shape[1]
    m = RNN["m"]
    K = X.shape[0]

    cache = {}
    loss = 0

    A = np.zeros(shape=(m, n))
    H = np.zeros(shape=(m, n+1))
    O = np.zeros(shape=(K, n))
    P = np.zeros(shape=(K, n))

    H[:, 0] = h_prev.flatten()



    for i in range(0, n):

        xt = X[:, i]

        A[:, i] = RNN["W"] @ H[:, i] + RNN["U"] @ xt + RNN['b'].flatten()
        H[:, i+1] = np.tanh(A[:, i])
        O[:, i] = RNN["V"] @ H[:, i+1] + RNN['c'].flatten()
        P[:, i] = softmax(O[:, i])


        loss += crossEntropyLoss(P[:, i], Y[:, i])
    
    loss = loss / n
    
    cache["A"] = A
    cache["H"] = H
    cache["O"] = O
    cache["P"] = P
    cache["X"] = X

    h_last = H[:, n]

    return loss, cache, h_last

def backwardPass(RNN, X, Y, cache):
    n = X.shape[1]
    grads = {}

    #A = cache["A"]
    H = cache["H"] 
    P = cache["P"]
    
    dL_dO = -(Y - P) / n
    dL_dV = dL_dO @ H[:, 1:].T 

    dL_dh = np.zeros(shape=(RNN["m"], n))
    dL_da = np.zeros(shape=(RNN["m"], n+1))

    dL_dh[:, n-1] = RNN["V"].T @ dL_dO[:, n-1]
    

    for t in range(n-1, -1, -1):

        dL_dh[:, t] = RNN["V"].T @ dL_dO[:, t] + RNN["W"].T @ dL_da[:, t+1]

        dL_da[:, t] = dL_dh[:, t] * (1 - H[:, t+1]**2) # Bcs: tanh(A[:,t]) = H[:, t+1] from forward pass 


    dL_da = dL_da[:, :n]
    dL_db = dL_da.sum(axis=1,  keepdims=True)
    dL_dc = dL_dO.sum(axis=1,  keepdims=True)

    dL_dW = np.dot(dL_da, H[:, :-1].T)
    dL_dU = np.dot(dL_da, X.T)


    grads["V"] = dL_dV
    grads["W"] = dL_dW
    grads["U"] = dL_dU
    #grads["O"] = dL_dO
    grads["b"] = dL_db
    grads["c"] = dL_dc

    return grads


def adam(RNN, grads, adamState, eta, eps=1e-8, beta1=0.9, beta2=0.999):
    
    adamState["t"] += 1

    for k in ["V", "W", "U", "b", "c"]:
        adamState["m"][k] = beta1 * adamState["m"][k] + (1 - beta1) * grads[k]
        m_hat = adamState["m"][k] / (1 - beta1 ** adamState["t"])
 
        adamState["v"][k] = beta2 * adamState["v"][k] + (1 - beta2) * grads[k]**2
        v_hat = adamState["v"][k] / (1 - beta2 ** adamState["t"])

        RNN[k] = RNN[k] - (eta / (np.sqrt( v_hat ) + eps)) * m_hat
    
    return RNN, adamState

    



def debugSynth():
    n = 25
    m = 100
    rng = np.random.default_rng()
    data, unique_chars, K, char_to_ind, ind_to_char = getData()
    X_chars = data[0:n]
    Y_chars = data[1:n+1]

    X = np.zeros(shape=(K, n))
    Y = np.zeros(shape=(K, n))
    h0 = np.zeros(shape=(m, 1))

    for i in range(n):
        X[char_to_ind[X_chars[i]], i] = 1
        Y[char_to_ind[Y_chars[i]], i] = 1

    RNN = initParams(rng=rng, K=K)
    x0 = X[:, 0:1] #Numpy slicing issue fix
    print("Shape x0:", x0.shape)
    print("Shape h0:", h0.shape)
    print("---------------")
    Y_onehot = synthesize(RNN, h0,x0,n,rng)
    indices = np.argmax(Y_onehot, axis=0)   # shape (n,) — one index per column
    text = ''.join(ind_to_char[i] for i in indices)
    print(text)
    print(Y)


def debugForwardPass():
    n = 25
    m = 100
    rng = np.random.default_rng()
    data, unique_chars, K, char_to_ind, ind_to_char = getData()
    X_chars = data[0:n]
    Y_chars = data[1:n+1]

    X = np.zeros(shape=(K, n))
    Y = np.zeros(shape=(K, n))
    h0 = np.zeros(shape=(m, 1))

    for i in range(n):
        X[char_to_ind[X_chars[i]], i] = 1
        Y[char_to_ind[Y_chars[i]], i] = 1

    RNN = initParams(rng=rng, K=K)
    loss, cache, h_last = forwardPass(RNN, X, Y, h0.flatten())
    print("loss:", loss)
    print("expected (log K):", np.log(K))


def debugGrads():
    n = 25
    m = 10

    rng = np.random.default_rng()
    data, unique_chars, K, char_to_ind, ind_to_char = getData()
    X_chars = data[0:n]
    Y_chars = data[1:n+1]

    X = np.zeros(shape=(K, n))
    Y = np.zeros(shape=(K, n))
    h0 = np.zeros(shape=(m, 1))

    for i in range(n):
        X[char_to_ind[X_chars[i]], i] = 1
        Y[char_to_ind[Y_chars[i]], i] = 1

    RNN = initParams(rng=rng, K=K, m=m, seq_length=n)
    loss, cache, h_last = forwardPass(RNN, X, Y, h0.flatten())
    
    grads = backwardPass(RNN, X, Y, cache)
    torch_grads = ComputeGradsWithTorch(X, np.argmax(Y, axis=0), h0, RNN)

    for k in ["V", "W", "U", "b", "c"]:
        print(k, relativeError(grads[k], torch_grads[k]))


def debugAdam():

    n = 25
    m = 10
   

    rng = np.random.default_rng()
    data, unique_chars, K, char_to_ind, ind_to_char = getData()
    X_chars = data[0:n]
    Y_chars = data[1:n+1]

    X = np.zeros(shape=(K, n))
    Y = np.zeros(shape=(K, n))
    h0 = np.zeros(shape=(m, 1))

    for i in range(n):
        X[char_to_ind[X_chars[i]], i] = 1
        Y[char_to_ind[Y_chars[i]], i] = 1

    

    RNN = initParams(rng=rng, K=K, m=m, seq_length=n)
    adamState = initAdam(RNN)   
    loss, cache, h_last = forwardPass(RNN, X, Y, h0.flatten())
    
    grads = backwardPass(RNN, X, Y, cache)
    loss1, cache, _ = forwardPass(RNN, X, Y, h0.flatten())

    RNN, adamState = adam(RNN, grads, adamState, eta=0.001)
    loss2, _, _ = forwardPass(RNN, X, Y, h0.flatten())
    print("Is:", loss1, ">", loss2, "?")
    print(loss1 > loss2)


def saveModel(smooth_loss, samples, best_RNN, best_loss, filename="training_log.pkl"):
    with open(filename, "wb") as f:
        pickle.dump({
            "smooth_loss": smooth_loss,
            "samples": samples,
            "best_RNN": best_RNN,
            "best_loss": best_loss,
        }, f)
    return


def generateBestPassage(best_RNN, m, K, rng, ind_to_char, char_to_ind, length=1000, seed_char='.'):
    h0 = np.zeros((m, 1))
    x0 = np.zeros((K, 1))
    x0[char_to_ind[seed_char], 0] = 1
    Y_synth = synthesize(best_RNN, h0, x0, length, rng)
    text = ''.join(ind_to_char[i] for i in np.argmax(Y_synth, axis=0))
    with open("best_passage.txt", "w") as f:
        f.write(text)
    return text


def train(rng, data, char_to_ind, ind_to_char, K, RNN, adamState, n, m, eta, maxEpoch):
    e = 0
    epoch = 0
    step = 0

    best_RNN = RNN
    best_loss = float("inf")

    hprev = np.zeros((m, 1))
    X = np.zeros(shape=(K, n))
    Y = np.zeros(shape=(K, n))
    smooth_loss = []
    samples = {}

    while step <= 100_000:
            

        X_chars = data[e:e+n]
        Y_chars = data[e+1:e+n+1]

        X = np.zeros(shape=(K, n))
        Y = np.zeros(shape=(K, n))
    

        for i in range(n):
            X[char_to_ind[X_chars[i]], i] = 1
            Y[char_to_ind[Y_chars[i]], i] = 1

        loss, cache, hprev = forwardPass(RNN, X, Y, hprev.flatten())

        if np.isnan(loss) or np.isinf(loss):
             break


        if len(smooth_loss) == 0:
            smooth_loss.append(loss)
        else:
            smooth_loss.append(smooth_loss[-1] * 0.999 + 0.001 * loss)

        if smooth_loss[-1] < best_loss:
            best_loss = smooth_loss[-1]
            best_RNN = copy.deepcopy(RNN)

        if step % 100 == 0:
            print(f"step {step}, smooth_loss {smooth_loss[-1]:.4f}")


        if step % 10_000 == 0:
            Y_synth = synthesize(RNN, hprev.reshape(m, 1), X[:, 0:1], 200, rng)
            text = ''.join(ind_to_char[i] for i in np.argmax(Y_synth, axis=0))
            samples[step] = text
            print(f"--- sample at step {step} ---\n{text}\n")
    
        grads = backwardPass(RNN, X, Y, cache)

        RNN, adamState = adam(RNN, grads, adamState, eta)

        step += 1
        e += n
        if e > (len(data) - n - 1):
            e = 0
            epoch +=1
            hprev = np.zeros((m, 1)).flatten()

    return best_RNN, smooth_loss, samples, best_loss
        


def main():
    n = 25
    m = 100
    eta = 0.001

    rng = np.random.default_rng()
    data, unique_chars, K, char_to_ind, ind_to_char = getData()


    RNN = initParams(rng=rng, K=K)
    adamState = initAdam(RNN)

    maxEpoch = 2

    best_RNN, smooth_loss, samples, best_loss = train(rng, data, char_to_ind, ind_to_char, K, RNN, adamState, n, m, eta, maxEpoch)
    saveModel(smooth_loss, samples, best_RNN, best_loss)

    plotSmoothLoss(smooth_loss)
    passage = generateBestPassage(best_RNN, m, K, rng, ind_to_char, char_to_ind)
    print("--- 1000-char passage from best model ---")
    print(passage)


if __name__ == "__main__":
    main()



    