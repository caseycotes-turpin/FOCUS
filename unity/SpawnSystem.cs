using System.Collections;
using UnityEngine;

/// <summary>
/// Drives the experimental timeline:
///   0-5 s      resting baseline (no targets)
///   wave 1     50 targets, one every 3 s (low load)
///   5 s pause
///   wave 2     50 targets, one every 2 s (high load)
///   5 s, then the application quits (which closes the CSV log).
/// Targets are pre-placed, inactive GameObjects activated in order.
/// </summary>
public class SpawnSystem : MonoBehaviour
{
    [Tooltip("Targets of wave 1 (low load), activated every 3 s.")]
    public GameObject[] wave1Targets = new GameObject[50];

    [Tooltip("Targets of wave 2 (high load), activated every 2 s.")]
    public GameObject[] wave2Targets = new GameObject[50];

    [Header("Timing (s)")]
    public float baselineDuration = 5f;
    public float wave1Interval = 3f;
    public float pauseDuration = 5f;
    public float wave2Interval = 2f;
    public float endDelay = 5f;

    void Start()
    {
        StartCoroutine(RunSession());
    }

    private IEnumerator RunSession()
    {
        yield return new WaitForSeconds(baselineDuration);

        Debug.Log("Wave 1 started");
        yield return SpawnWave(wave1Targets, wave1Interval, 1);

        yield return new WaitForSeconds(pauseDuration);

        Debug.Log("Wave 2 started");
        yield return SpawnWave(wave2Targets, wave2Interval, 2);

        yield return new WaitForSeconds(endDelay);
        Application.Quit();
    }

    private IEnumerator SpawnWave(GameObject[] targets, float interval, int waveNumber)
    {
        for (int i = 0; i < targets.Length; i++)
        {
            targets[i].SetActive(true);
            yield return new WaitForSeconds(interval);
            Debug.Log($"Wave {waveNumber}, target {i}");
        }
    }
}
