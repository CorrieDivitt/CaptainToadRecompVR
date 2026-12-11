// Captain Toad VR: what the OpenXR host (ct_xr_host.cpp) tells the camera stereo (ct_stereo.cpp).
#pragma once

// One eye for the frame being drawn, in the room: relative to the point the player recentred at
// (x right, y up, -z ahead of the player at that moment).
struct CtVrEye {
    double rot[9];                              // row-major: the eye's axes in the room's frame
    double pos[3];                              // the eye's position there, metres
    double tanLeft, tanRight, tanUp, tanDown;   // the eye's frustum (tangents; left and down are negative)
};

// Everything the frame being drawn needs.
struct CtVrFrame {
    CtVrEye eye[2];
    // The course as a model in the room: the point the game camera looks at (kept on the camera's axis,
    // ct_stereo.cpp) sits at `table`, the game world's up is the room's up (level; false: the game
    // camera's own axes), the camera's heading is the player's "ahead", and unitsPerMetre game units
    // make one metre, so a smaller number is a larger model.
    double unitsPerMetre;
    bool level;
    double table[3];                            // metres, the room's frame
    // The game's flat layout draws (HUD, pause menu) on a panel fixed in the room, facing the player.
    bool hud;
    double hudCentre[3];                        // metres, the room's frame
    double hudHalfWidth;                        // metres; the panel is 16:9
    unsigned serial;                            // of a frame the game's own camera was driven with (below); else 0
    // driven frames only: the View the game was given, as a pose in the room (the head, or the head's
    // place looking at the table), where the game's own camera sits in that View's space (the game still
    // centres its sky there), and the game's own lens (1 / tan of its half angles; its shaders' lens
    // rows still carry it when the host widened the projection)
    double headRot[9], headPos[3];
    double gameCamera[3];
    double gameLens[2];
    double focus;                               // game units from the head to the table: where the course is
    double nearUnits;                           // s11p: first person: the near plane wanted, game units (0: the game's own)
};

// Driving the game's camera (P4.2). The host's hook on the game's camera update replaces the camera's
// View with the head's (the centre between the eyes, placed in the course by the same table transform),
// so the game itself draws, culls, lights and shadows from where the player's head is. ct_stereo.cpp
// then only has to move each eye half the eye distance sideways and give it its lens. It recognises
// such a View by asking the host: true and the frame that View was made for, or false (the game's own
// camera: the whole transform is applied to the picture's matrices as before).
typedef bool (*CtVrLookup)(const float* view12, CtVrFrame* out);
void ct_stereo_set_lookup(CtVrLookup lookup);
// The serial of the driven frame last drawn since the last call (0: none).
unsigned ct_stereo_take_driven();
// Frame trace (F7 burst): frame > 0 starts that frame's records in <dir>/trace.txt, 0 closes the file.
// One line for each set of uniforms an eye is given: what every matrix in it was taken for.
void ct_stereo_trace(int frame, const char* dir);

// Where the course is (session 4b): the box around the places of the objects drawn in the last finished
// frame, from the World matrix at the start of each uniform set that also held a camera matrix. The far
// 4% of the distinct values at each end of every axis are left out (sky, backdrop). False until a frame had 16 such objects;
// seq counts the boxes made.
bool ct_stereo_frame_box(double lo[3], double hi[3], unsigned* seq);

// Render thread, at a frame boundary: the next frame's eyes (null: no head tracking, the fixed sideways
// shift of the monitor's 3D output).
void ct_stereo_set_eyes(const CtVrFrame* frame);
// Camera matrices re-targeted to a tracked eye since the last call (0: the frame had no course camera,
// so its picture is flat and belongs on a screen, not around the player).
unsigned ct_stereo_take_tracked();

// Plan B (session 5): the game draws its scene once for each eye. Render thread, in the order of the
// game's draws: the eye whose draws follow (0 left, 1 right), -1 for none (the eye is then the one the
// renderer names, as before). ct_stereo.cpp re-targets with that eye's matrices whatever eye the
// renderer asks for.
void ct_stereo_planb_eye(int eye);
// Game thread: the View of each eye for the camera whose driven View is head12 (made by
// ct_xr_drive_camera in this game frame). False: none (no headset, not driven, another frame).
bool ct_xr_eye_views(const float* head12, float* left12, float* right12);
// s12r, render thread: the HUD panel's matrix for each eye (row-major 4x4: layout point (x/640, y/360, 0, 1) -> clip). False: layouts are not on the panel.
bool ct_stereo_hud_matrices(double out[2][16]);
// s12t: the panel's matrix for one eye of the given frame (the frame whose draw made that eye's picture). False: no camera.
bool ct_stereo_hud_matrix_for(const CtVrFrame& f, int eye, double out[16]);
