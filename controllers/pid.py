class PID:
    def __init__(self, kp, ki, kd, output_limit=200):
        self.kp,self.ki,self.kd = kp,ki,kd
        self.limit = abs(output_limit)
        self.integral = 0.0
        self.previous_error = 0.0
        self.initialized = False

    def compute(self, target, measured, dt):
        if dt <= 0: return 0.0
        error = target-measured
        self.integral += error*dt
        derivative = 0.0 if not self.initialized else (error-self.previous_error)/dt
        self.previous_error, self.initialized = error, True
        output = self.kp*error+self.ki*self.integral+self.kd*derivative
        return max(-self.limit,min(self.limit,output))
