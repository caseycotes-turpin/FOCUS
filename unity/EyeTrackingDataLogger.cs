using System;
using System.Globalization;
using System.IO;
using TMPro;
using Unity.XR.PXR;
using UnityEngine;
using UnityEngine.Android;

/// <summary>
/// Records eye-tracking telemetry on the Pico Neo 3 Pro Eye, one CSV row per rendered frame.
/// For each frame it logs: timestamp, blink state, angular gaze velocity, I-VT gaze state
/// (Fixation / Saccade / Blink), combined gaze direction (unit vector), the tag and name of the
/// object hit by a gaze raycast, and the current task score.
///
/// Attach this component to a child of the main camera: its local rotation is driven by the
/// combined gaze orientation returned by the Pico SDK.
///
/// Note: the CSV column names are kept in French because the downstream Python pipeline
/// (01_ground_truth.py, 02_feature_engineering.py) expects them.
/// </summary>
public class EyeTrackingDataLogger : MonoBehaviour
{
    [Header("Recording")]
    [Tooltip("Maximum gaze raycast distance (m).")]
    public float raycastDistance = 50f;

    [Header("I-VT classification")]
    [Tooltip("Angular velocity (deg/s) above which a sample is classified as a saccade.")]
    public float saccadeVelocityThreshold = 30f;

    [Tooltip("Eye openness below which both eyes are considered closed (blink).")]
    public float blinkOpennessThreshold = 0.1f;

    [Header("Debug")]
    [Tooltip("Optional on-screen text showing the CSV file path.")]
    public TMP_Text debugText;

    private const string EyeTrackingPermission = "com.picovr.permission.EYE_TRACKING";
    private const string CsvHeader =
        "Temps(s),Clignement,VitesseAngulaire,EtatRegard,DirRegardX,DirRegardY,DirRegardZ,TagObjetTouche,NomObjetTouche,Score";

    /// <summary>Raised every frame with the new sample (consumed by EngagementMonitor).</summary>
    public event Action<GazeSample> SampleRecorded;

    private StreamWriter csvWriter;
    private Vector3 previousGazeDirection;

    void Start()
    {
        if (!Permission.HasUserAuthorizedPermission(EyeTrackingPermission))
        {
            Debug.Log("Requesting eye-tracking permission...");
            Permission.RequestUserPermission(EyeTrackingPermission);
        }

        // One CSV file per session, named after the session start time, in the headset's internal storage.
        string sessionId = DateTime.Now.ToString("yyyy-MM-dd_HH-mm");
        string filePath = Path.Combine(Application.persistentDataPath, $"{sessionId}_EyeTracking.csv");

        csvWriter = new StreamWriter(filePath) { AutoFlush = true };
        csvWriter.WriteLine(CsvHeader);

        Debug.Log("CSV recording started: " + filePath);
        if (debugText != null) debugText.text = "File created: " + filePath;

        previousGazeDirection = transform.forward;
        StartEyeTrackingIfSupported();
    }

    private void StartEyeTrackingIfSupported()
    {
        bool isSupported = false;
        int supportedModesCount = 0;
        EyeTrackingMode supportedMode = new EyeTrackingMode();
        PXR_MotionTracking.GetEyeTrackingSupported(ref isSupported, ref supportedModesCount, ref supportedMode);

        if (isSupported)
        {
            Debug.Log("Eye tracking supported. Starting sensors...");
            EyeTrackingStartInfo startInfo = new EyeTrackingStartInfo();
            PXR_MotionTracking.StartEyeTracking(ref startInfo);
        }
        else
        {
            Debug.LogWarning("Eye tracking not supported or not detected.");
        }
    }

    void Update()
    {
        // 1. Retrieve eye-tracking data from the Pico SDK.
        EyeTrackingDataGetInfo info = new EyeTrackingDataGetInfo
        {
            displayTime = 0,
            flags = EyeTrackingDataGetFlags.PXR_EYE_DEFAULT
        };
        EyeTrackingData eyeData = new EyeTrackingData();

        if (PXR_MotionTracking.GetEyeTrackingData(ref info, ref eyeData) != 0) return;

        // 1a. Blink: both eyes nearly closed.
        float leftOpenness = 0f, rightOpenness = 0f;
        PXR_MotionTracking.GetEyeOpenness(ref leftOpenness, ref rightOpenness);
        bool isBlink = leftOpenness < blinkOpennessThreshold && rightOpenness < blinkOpennessThreshold;

        // 1b. Combined gaze orientation (eyeDatas[2] = combined; [0] = left, [1] = right).
        var gazeOrientation = eyeData.eyeDatas[2].pose.orientation;
        transform.localRotation = new Quaternion(gazeOrientation.x, gazeOrientation.y, gazeOrientation.z, gazeOrientation.w);
        Vector3 gazeDirection = transform.forward;

        // 2. I-VT: angle between consecutive gaze directions divided by the frame interval.
        float angularVelocity = Vector3.Angle(previousGazeDirection, gazeDirection) / Time.deltaTime; // deg/s
        bool isSaccade = angularVelocity > saccadeVelocityThreshold;
        string gazeState = isBlink ? "Blink" : (isSaccade ? "Saccade" : "Fixation");
        previousGazeDirection = gazeDirection;

        // 3. Gaze raycast from the camera (parent) along the gaze direction.
        string hitTag = "Rien";   // "nothing" (value kept for pipeline compatibility)
        string hitName = "Aucun"; // "none"
        Vector3 origin = transform.parent != null ? transform.parent.position : transform.position;

        if (Physics.Raycast(new Ray(origin, gazeDirection), out RaycastHit hit, raycastDistance))
        {
            hitName = hit.collider.name;
            if (hit.collider.CompareTag("stimuli")) hitTag = "stimuli";
            else if (hit.collider.CompareTag("distraction")) hitTag = "distraction";
            else hitTag = "autre"; // "other"
        }

        // 4. Write one CSV row (InvariantCulture forces '.' as decimal separator).
        csvWriter.WriteLine(string.Format(CultureInfo.InvariantCulture,
            "{0:F3},{1},{2:F2},{3},{4:F3},{5:F3},{6:F3},{7},{8},{9}",
            Time.time, isBlink, angularVelocity, gazeState,
            gazeDirection.x, gazeDirection.y, gazeDirection.z, hitTag, hitName, LaserProjectile.score));

        // 5. Publish the sample to the real-time pipeline.
        SampleRecorded?.Invoke(new GazeSample
        {
            angularVelocity = angularVelocity,
            gazeState = isBlink ? GazeSample.Blink : (isSaccade ? GazeSample.Saccade : GazeSample.Fixation),
            isBlink = (byte)(isBlink ? 1 : 0),
            dirX = gazeDirection.x, dirY = gazeDirection.y, dirZ = gazeDirection.z
        });
    }

    void OnDestroy()
    {
        if (csvWriter == null) return;
        csvWriter.Close();
        Debug.Log("CSV file saved and closed.");
        if (debugText != null) debugText.text = "CSV file saved and closed.";
    }
}
