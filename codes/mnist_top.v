module mnist_top (
    input  wire        clk,
    input  wire        rst_n,          // active-low reset
    input  wire        start,          // active low

    output reg  [3:0]  pred,           // predicted digit 0-9
    output reg         done            // pulses high for 1 cycle when pred is valid
);
    parameter dense1_shift = 8; // default
    parameter dense2_shift = 8; // default

    localparam S_IDLE   = 3'd0;
    localparam S_POOL   = 3'd1;
    localparam S_DENSE1 = 3'd2;
    localparam S_DENSE2 = 3'd3;
    localparam S_ARGMAX = 3'd4;
    localparam S_DONE   = 3'd5;

    reg [2:0] state;

	 reg signed [7:0] img [0:783];
    reg signed [7:0]  W1 [0:6271];
    reg signed [31:0] B1 [0:31];
    reg signed [7:0]  W2 [0:319];
    reg signed [31:0] B2 [0:9];

    initial begin
		  $readmemh("image.mem",img);
        $readmemh("W1.mem", W1);
        $readmemh("B1.mem", B1);
        $readmemh("W2.mem", W2);
        $readmemh("B2.mem", B2);
    end

    reg signed [7:0]  pooled  [0:195];
    reg signed [7:0]  hidden  [0:31];
    reg signed [31:0] logits  [0:9];

    integer i, j, k;

    // Temporaries
    reg signed [31:0] sum;     // pool 4-pixel sum (needs 10 bits, use 32 for safety)
    reg signed [31:0] acc;     // accumulator for dense layers
    reg signed [31:0] shifted; // post-shift value before clamp
    reg signed [31:0] mx;      // argmax running max
    integer           best;    // argmax best index (blocking temp) — FIX #7

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= S_IDLE;
            done  <= 1'b0;
            pred  <= 4'd0;
        end else begin
            done <= 1'b0; // default: not done

            case (state)

                S_IDLE: begin
                    if (!start)
                        state <= S_POOL;
                end

                S_POOL: begin
                    k = 0;
                    for (i = 0; i < 28; i = i + 2) begin
                        for (j = 0; j < 28; j = j + 2) begin
                            sum = $signed(img[i*28 + j])       +
                                  $signed(img[(i+1)*28 + j])   +
                                  $signed(img[i*28 + j+1])     +
                                  $signed(img[(i+1)*28 + j+1]);

                            if (sum >= 0)
                                pooled[k] <= (sum + 32'sd2) >>> 2;   //  FIX
                            else
                                pooled[k] <= (sum - 32'sd2) >>> 2;   //  FIX

                            k = k + 1;
                        end
                    end
                    state <= S_DENSE1;
                end

                S_DENSE1: begin
                    for (j = 0; j < 32; j = j + 1) begin
                        acc = B1[j];
                        for (i = 0; i < 196; i = i + 1)
                            acc = acc + ($signed(W1[j*196 + i]) * $signed(pooled[i]));

                        // ReLU
                        if (acc < 0)
                            acc = 32'sd0;

                        // Shift
                        shifted = acc >>> dense1_shift;

                        // ClampInt8 to [-128, 127]
                        if      (shifted > 32'sd127)  hidden[j] <= 8'sd127;
                        else if (shifted < -32'sd128) hidden[j] <= -8'sd128;
                        else                          hidden[j] <= shifted[7:0];
                    end
                    state <= S_DENSE2;
                end

                // ----- DENSE2: fully-connected + shift (no ReLU, no clamp) -----
                S_DENSE2: begin
                    for (j = 0; j < 10; j = j + 1) begin
                        acc = B2[j];
                        for (i = 0; i < 32; i = i + 1)
                            acc = acc + ($signed(W2[j*32 + i]) * $signed(hidden[i]));

                        logits[j] <= acc >>> dense2_shift;
                    end
                    state <= S_ARGMAX;
                end

                S_ARGMAX: begin
                    mx   = logits[0];
                    best = 0;                          //  blocking temp
                    for (k = 1; k < 10; k = k + 1) begin
                        if (logits[k] > mx) begin
                            mx   = logits[k];
                            best = k;                  //  blocking — tracks true max
                        end
                    end
                    pred  <= best[3:0];                //  single non-blocking at end
                    state <= S_DONE;
                end

                S_DONE: begin
                    done  <= 1'b1;
                    state <= S_IDLE;
                end

                default: state <= S_IDLE;

            endcase
        end
    end

endmodule
